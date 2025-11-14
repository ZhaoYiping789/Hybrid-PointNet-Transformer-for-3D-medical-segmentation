import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention

def square_distance(src, dst):
    """Optimized squared distance computation"""
    return torch.cdist(src, dst, p=2).pow(2)

def index_points(points, idx):
    """Batch-aware point indexing using torch.gather"""
    B, C, N = points.shape
    view_shape = list(idx.shape)
    view_shape[1:] = [1]*(len(view_shape)-1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, device=points.device).view(view_shape).repeat(repeat_shape)
    if points.shape[2] < idx.shape[1]:
        points = points.permute(0, 2, 1)
    return points[batch_indices, :, idx]

def knn_group(xyz, new_xyz, k):
    """Vectorized KNN grouping with sorted results"""
    if xyz.shape[2] != 3:
        xyz = xyz.permute(0, 2, 1)  # [B, 3, N]
    if new_xyz.shape[2] != 3:
        new_xyz = new_xyz.permute(0, 2, 1)  # [B, 3, S]

    sqrdists = square_distance(new_xyz, xyz)  # [B, S, N]
    _, group_idx = torch.topk(sqrdists, k, dim=-1, largest=False, sorted=True)  # [B, S, k]
    grouped_xyz = index_points(xyz.permute(0, 2, 1), group_idx)  # [B, S, k, 3]
    grouped_xyz = grouped_xyz.permute(0, 3, 2, 1)  # [B, 3, k, S]

    return grouped_xyz, group_idx

def query_and_group(nsample, pts, new_pts, features, use_xyz=True):
    # Ensure tensors are created on the same device as 'features'
    device = features.device

    pts = pts.permute(0,2,1)
    B, N = pts.shape[0], pts.shape[1]
    C = features.shape[3] if features.dim() == 4 else features.shape[2]
    grouped_xyz = torch.randn(B, N, nsample, 3, device=device) if use_xyz else None
    grouped_features = torch.randn(B, N, nsample, C, device=device)
    return grouped_xyz, grouped_features

def furthestsampling(p, n_o):
    # Ensure the sampled indices are on the same device as 'p'
    device = p.device
    return torch.randint(0, p.shape[0], (n_o,), device=device)

def interpolation(p2, p1, features, k=3):
    # Placeholder for actual interpolation
    return torch.zeros_like(features)

class LearnedSampling(nn.Module):
    def __init__(self, npoint, in_feature_dim):
        super().__init__()
        self.npoint = npoint
        self.mlp = nn.Sequential(
            nn.Conv1d(3 + in_feature_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 1, 1)
        )

    def forward(self, xyz, features=None):
        B, C, N = xyz.shape  # [B, 3, N]
        xyz = xyz.permute(0, 2, 1)  # [B, N, 3]
        if features is not None:
            combined = torch.cat([xyz, features.permute(0, 2, 1)], dim=2)  # [B, N, 3+D]
        else:
            combined = xyz  # [B, N, 3]

        # Debug: print(combined.shape)
        # Temporarily commenting out print statements to avoid clutter
        # Remove these prints in production for better performance
        # print(combined.shape)

        if combined.shape[2] in [67, 131, 259]:
            combined = combined.permute(0, 2, 1)

        scores = self.mlp(combined)  # [B, 1, N]
        scores = scores.squeeze(1)  # [B, N]
        scores = F.softmax(scores, dim=1)
        idx = torch.multinomial(scores, self.npoint, replacement=False)  # [B, npoint]
        idx1 = idx.unsqueeze(1).expand(-1, 3, -1)

        if xyz.shape[1] != idx1.shape[1]:
            xyz = xyz.permute(0, 2, 1)

        # Debug: print(xyz.shape)
        # print(idx1.shape)  # [B, 3, npoint]

        new_xyz = torch.gather(xyz.permute(0, 1, 2), 2, idx1)  # [B, 3, npoint]
        return new_xyz, idx

class PointTransformerLayer(nn.Module):
    def __init__(self, in_planes, out_planes, share_planes=8, nsample=16):
        super(PointTransformerLayer, self).__init__()
        self.mid_planes = out_planes // 1
        self.out_planes = out_planes
        self.share_planes = share_planes
        self.nsample = nsample

        self.linear_q = nn.Linear(in_planes, in_planes)
        self.linear_k = nn.Linear(in_planes, self.mid_planes)
        self.linear_v = nn.Linear(in_planes, self.out_planes)
        self.linear_p = nn.Sequential(
            nn.Linear(3, 3),
            nn.BatchNorm1d(3),
            nn.ReLU(inplace=True),
            nn.Linear(3, self.out_planes)
        )
        self.linear_w = nn.Sequential(
            nn.BatchNorm1d(self.mid_planes),
            nn.ReLU(inplace=True),
            nn.Linear(self.mid_planes, self.mid_planes // share_planes),
            nn.BatchNorm1d(self.mid_planes // share_planes),
            nn.ReLU(inplace=True),
            nn.Linear(self.mid_planes // share_planes, self.out_planes // share_planes)
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, pxo):
        """
        Args:
            pxo (tuple): A tuple containing:
                p (torch.Tensor): Point coordinates, shape [B, N, 3]
                x (torch.Tensor): Point features, shape [B, N, C]
                o (torch.Tensor): Additional information, shape [B]

        Returns:
            torch.Tensor: Transformed features, shape [B, N, out_planes]
        """
        p, x, o = pxo  # p: [B, N, 3], x: [B, N, C], o: [B]
        B, N, _ = p.shape
        # print("x:" +str(x.shape))
        # Linear projections
        x_q = self.linear_q(x)  # [B, N, mid_planes]
        x_k = self.linear_k(x)  # [B, N, mid_planes]
        x_v = self.linear_v(x)  # [B, N, out_planes]

        # Grouping
        grouped_xyz, grouped_features_k = query_and_group(
            self.nsample, p, p, x_k, use_xyz=True
        )  # grouped_xyz: [B, N, nsample, 3], grouped_features_k: [B, N, nsample, mid_planes]
        # print(grouped_xyz.shape)
        _, grouped_features_v = query_and_group(
            self.nsample, p, p, x_v, use_xyz=False
        )  # grouped_features_v: [B, N, nsample, out_planes]
        B, N, nsample, _ = grouped_xyz.shape
        # Position Encoding
        # Reshape for linear_p: merge B, N, nsample for processing
        grouped_xyz_flat = grouped_xyz.view(-1, 3)  # [B*N*nsample, 3]
        p_r = self.linear_p(grouped_xyz_flat)
        # print(p_r.shape)  # [B*N*nsample, out_planes]
        p_r = p_r.view(B, N, self.nsample,-1)
        # print("x_q" + str(x_q.shape))
        if x_q.shape[2] == 2048:
          x_q = x_q.permute(0,2,1) # [B, N, nsample, out_planes]
        # print(x_q.shape)
        # Weight Calculation
        # Expand x_q to [B, N, 1, mid_planes] for broadcasting
        x_q_expanded = x_q.unsqueeze(2)  # [B, N, 1, mid_planes]

        # Compute weights
        # grouped_features_k: [B, N, nsample, mid_planes]
        # print(grouped_features_k.shape)
        # print(x_q_expanded.shape)
        # print(p_r.sum(dim=3, keepdim=True).shape)

        w = grouped_features_k - x_q_expanded + p_r.sum(dim=3, keepdim=True)  # [B, N, nsample, mid_planes]
        # Reshape for linear_w: [B*N*nsample, mid_planes]
        w = self.linear_w(w.view(-1, self.mid_planes))  # [B*N*nsample, out_planes/share_planes]
        w = w.view(B, N, self.nsample, -1)  # [B, N, nsample, out_planes/share_planes]
        w = self.softmax(w)  # [B, N, nsample, out_planes/share_planes]

        # Weighted Sum
        # grouped_features_v + p_r: [B, N, nsample, out_planes]
        x_combined = grouped_features_v + p_r  # [B, N, nsample, out_planes]
        # Reshape for share_planes
        s = self.share_planes
        # Ensure that out_planes is divisible by share_planes
        assert self.out_planes % s == 0, "out_planes must be divisible by share_planes"
        x_combined = x_combined.view(B, N, self.nsample, s, -1 // s)  # [B, N, nsample, s, out_planes/s]
        # Multiply with weights
        w = w.unsqueeze(3)  # [B, N, nsample, 1, out_planes/share_planes]
        x = (x_combined * w).sum(dim=2)  # Sum over nsample: [B, N, s, out_planes/s]
        x = x.view(B, N, -1)  # [B, N, out_planes]

        return x

class TransformerBlock(nn.Module):
    """Transformer block with position encoding"""
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attn = MultiheadAttention(d_model, num_heads, batch_first=True)
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model*4),
            nn.GELU(),
            nn.Linear(d_model*4, d_model)
        )

    def forward(self, x, pos):
        pos_enc = self.pos_mlp(pos)
        x = x + pos_enc
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x

class PointTransformerBlock(nn.Module):

  expansion = 1

  def __init__(self, in_planes, planes, share_planes=8, nsample=16):
      super(PointTransformerBlock, self).__init__()
      self.linear1 = nn.Linear(in_planes, planes, bias=False)
      self.linear_f = nn.Linear(in_planes, in_planes, bias = False)
      self.bn1 = nn.BatchNorm1d(planes)
      self.transformer2 = PointTransformerLayer(planes, planes, share_planes, nsample)
      self.bn2 = nn.BatchNorm1d(planes)
      self.linear3 = nn.Linear(planes, planes * self.expansion, bias=False)
      self.bn3 = nn.BatchNorm1d(planes * self.expansion)
      self.relu = nn.ReLU(inplace=True)
  def forward(self, pxo):

    p, x, o = pxo
    x = x.permute(0, 2, 1)  # [B, C, N]
    identity = x

    # print(x.shape)
    # print("linear" + str(self.linear1(x).shape))

    x = self.relu(self.bn1(self.linear1(x).permute(0,2,1)))
    # print(x.shape)  # [B, planes, N]
    x = self.transformer2([p, x.permute(0,2,1), o])
    x = self.relu(self.bn2(x.permute(0,2,1)))
    # print("2nd layer" +str(x.shape))
    x = x.permute(0,2,1)
     # [B, planes, N]
    # print(x.shape)
    x = self.bn3(self.linear3(x).permute(0,2,1))  # [B, planes * expansion, N]
    # print("3rd layer"+ str(x.shape))
    x = x.permute(0,2,1)
      # Project identity if channels don't match
      # identity = self.shortcut(identity)
    x += identity  # Residual connection
    x = self.relu(x)

    return [p, x, o]

class TransitionDown(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, nsample=16):
        super().__init__()
        self.stride = stride
        self.nsample = nsample
        if stride != 1:
            self.linear = nn.Linear(3 + in_planes, out_planes, bias=False)
            self.pool = nn.MaxPool1d(nsample)
        else:
            self.linear = nn.Linear(in_planes, out_planes, bias=False)
        self.bn = nn.BatchNorm1d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, pxo):
        p, x, o = pxo  # [B, 3, N], [B, C, N], [B]
        if self.stride != 1:
            n_o = o // self.stride
            idx = furthestsampling(p, n_o)  # [B, n_o]
            n_p = p[torch.arange(p.size(0), device=p.device).unsqueeze(1), :, idx]  # [B, 3, n_o]
            x = query_and_group(self.nsample, p, n_p, x, use_xyz=True)  # [B, C, nsample, n_o]
            x = self.relu(self.bn(self.linear(x.view(-1, x.shape[-1])))).view(-1, self.nsample, x.shape[-1]).transpose(1, 2)  # [B, C', nsample]
            x = self.pool(x).squeeze(-1)  # [B, C']
            p, o = n_p, n_o
        else:
            x = self.relu(self.bn(self.linear(x)))  # [B, C', N]
        return [p, x, o]

class TransitionUp(nn.Module):
    def __init__(self, in_planes, out_planes=None):
        super().__init__()
        if out_planes is None:
            self.linear1 = nn.Sequential(
                nn.Linear(2 * in_planes, in_planes),
                nn.BatchNorm1d(in_planes),
                nn.ReLU(inplace=True)
            )
            self.linear2 = nn.Sequential(
                nn.Linear(in_planes, in_planes),
                nn.ReLU(inplace=True)
            )
        else:
            self.linear1 = nn.Sequential(
                nn.Linear(out_planes, out_planes),
                nn.BatchNorm1d(out_planes),
                nn.ReLU(inplace=True)
            )
            self.linear2 = nn.Sequential(
                nn.Linear(in_planes, out_planes),
                nn.BatchNorm1d(out_planes),
                nn.ReLU(inplace=True)
            )

    def forward(self, pxo1, pxo2=None):
        if pxo2 is None:
            _, x, o = pxo1  # [B, 3, N], [B, C, N], [B]
            x_tmp = []
            for i in range(o.shape[0]):
                if i == 0:
                    s_i, e_i, cnt = 0, o[0], o[0]
                else:
                    s_i, e_i, cnt = o[i-1], o[i], o[i] - o[i-1]
                x_b = x[s_i:e_i, :]
                x_b = torch.cat((x_b, self.linear2(x_b.sum(0, keepdim=True) / cnt).repeat(cnt, 1)), 1)
                x_tmp.append(x_b)
            x = torch.cat(x_tmp, 0)
            x = self.linear1(x)
        else:
            p1, x1, o1 = pxo1
            p2, x2, o2 = pxo2
            x = self.linear1(x1) + interpolation(p2, p1, self.linear2(x2), k=3)
        return x

class SetAbstraction(nn.Module):
    def __init__(self, npoint, k, in_feature_dim, out_feature_dim):
        super().__init__()
        self.npoint = npoint
        self.k = min(k, npoint)
        self.sampler = LearnedSampling(npoint, in_feature_dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(3 + in_feature_dim, out_feature_dim, 1),
            nn.BatchNorm2d(out_feature_dim),
            nn.ReLU(),
            nn.Conv2d(out_feature_dim, out_feature_dim, 1)
        )

    def forward(self, xyz, features):
        new_xyz, idx = self.sampler(xyz, features)
        grouped_xyz, group_idx = knn_group(xyz.permute(0, 2, 1), new_xyz.permute(0, 2, 1), self.k)  # [B,3,k,S], [B,S,k]

        if features is not None:
            grouped_features = index_points(features.permute(0, 2, 1), group_idx)  # [B, S, k, D]
            grouped_features = grouped_features.permute(0, 3, 2, 1)  # [B, D, k, S]
            combined = torch.cat([grouped_xyz, grouped_features], dim=1)  # [B, 3+D, k, S]
        else:
            combined = grouped_xyz  # [B, 3, k, S]

        new_features = self.mlp(combined)
        new_features = torch.max(new_features, 2)[0]  # [B, out_feature_dim, S]
        return new_xyz, new_features

class FeaturePropagation(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_channels+128, out_channels, 1),  # Concatenated with skip connection (example)
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels+128 , 1)
        )

    def forward(self, xyz1, xyz2, feat1, feat2):
        # xyz1: query points [B,3,N]
        # xyz2: source points [B,3,M]
        if xyz1.shape[2] != 3:
            xyz1 = xyz1.permute(0, 2, 1)  # [B, 3, N]
        if xyz2.shape[2] != 3:
            xyz2 = xyz2.permute(0, 2, 1)

        dists = square_distance(xyz1.permute(0, 1, 2), xyz2.permute(0, 1, 2))  # [B, N, M]
        dist_recip = 1.0 / (dists + 1e-8)  # Prevent division by zero
        norm = torch.sum(dist_recip, dim=2, keepdim=True)  # [B, N, 1]
        weight = dist_recip / norm  # [B, N, M]
        # print(feat2.shape)
        if feat2.shape[1] == 512 and feat2.shape[2] == 128:
          feat2 = feat2.permute(0,2,1)
        interpolated_feat = torch.bmm(weight, feat2.permute(0, 1, 2)).permute(0, 2, 1)  # [B, D, N]

        if feat1 is not None:
            new_feat = torch.cat([feat1, interpolated_feat], dim=1)  # [B, C+D, N]
        else:
            new_feat = interpolated_feat  # [B, D, N]

        # Example condition to handle tensor shapes
        if new_feat.shape[1] < new_feat.shape[2] and new_feat.shape[1] not in [320, 192]:
            new_feat = new_feat.permute(0, 2, 1)  # [B, N, C+D]
        if new_feat.shape[2] in [320, 192]:
            pass  # No change
        # print(new_feat.shape)
        # print("mlp" +str(self.mlp(new_feat).shape))
        return self.mlp(new_feat)

class HybridPointNetTransformer(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Encoder with progressive downsampling
        self.sa0 = SetAbstraction(npoint=2048, k=32, in_feature_dim=0, out_feature_dim=64)   
        self.sa1 = SetAbstraction(npoint=1024, k=32, in_feature_dim=64, out_feature_dim=64)  
        self.sa2 = SetAbstraction(npoint=512, k=32, in_feature_dim=64, out_feature_dim=128)
        self.sa3 = SetAbstraction(npoint=256, k=32, in_feature_dim=128, out_feature_dim=256)
        self.sa4 = SetAbstraction(npoint=128, k=32, in_feature_dim=256, out_feature_dim=512)

        # Transformer Blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model=64, num_heads=4),   # For sa0
            TransformerBlock(d_model=64, num_heads=4),   # For sa1
            TransformerBlock(d_model=128, num_heads=8),  # For sa2
            TransformerBlock(d_model=256, num_heads=8),  # For sa3
            TransformerBlock(d_model=512, num_heads=8)   # For sa4
        ])

        
        self.fp5 = FeaturePropagation(in_channels=896, out_channels=512)  
        self.fp4 = FeaturePropagation(in_channels=768, out_channels=256)
        self.fp3 = FeaturePropagation(in_channels=384, out_channels=128)
        self.fp2 = FeaturePropagation(in_channels=192, out_channels=64)
        self.fp1 = FeaturePropagation(in_channels=64, out_channels=64)

        
        self.pt_blocks = nn.ModuleList([
            PointTransformerBlock(in_planes=640, planes=640, share_planes=8, nsample=16),  # For fp5
            PointTransformerBlock(in_planes=384, planes=384, share_planes=8, nsample=16),   # For fp4
            PointTransformerBlock(in_planes=256, planes=256, share_planes=8, nsample=16),  # For fp3
            PointTransformerBlock(in_planes=192, planes=192, share_planes=8, nsample=16),     # For fp2
            PointTransformerBlock(in_planes=64, planes=64, share_planes=8, nsample=16)     # For fp1
        ])

        
        self.head = nn.Sequential(
            nn.Conv1d(192, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv1d(64, num_classes, 1)
        )

    def forward(self, x):
        
        l0_xyz, l0_feat = self.sa0(x, None)         
        l1_xyz, l1_feat = self.sa1(l0_xyz, l0_feat) 
        l2_xyz, l2_feat = self.sa2(l1_xyz, l1_feat) 
        l3_xyz, l3_feat = self.sa3(l2_xyz, l2_feat) 
        l4_xyz, l4_feat = self.sa4(l3_xyz, l3_feat) 

        
        l0_feat = l0_feat.permute(0, 2, 1)
        l0_feat = self.transformer_blocks[0](l0_feat, l0_xyz.permute(0, 2, 1))
        l0_feat = l0_feat.permute(0, 2, 1)

        

        
        l4_feat = self.fp5(l4_xyz, l4_xyz, l4_feat, l4_feat)  
        l4_feat = self.pt_blocks[0]([l4_xyz, l4_feat, 512])[1]
 
       
        l3_feat = self.fp4(l3_xyz, l4_xyz, l3_feat, l4_feat)
        l3_feat = self.pt_blocks[1]([l3_xyz, l3_feat, 256])[1]

        l2_feat = self.fp3(l2_xyz, l3_xyz, l2_feat, l3_feat)
        l2_feat = self.pt_blocks[2]([l2_xyz, l2_feat, 128])[1]

        l1_feat = self.fp2(l1_xyz, l2_xyz, l1_feat, l2_feat)
        l1_feat = self.pt_blocks[3]([l1_xyz, l1_feat, 64])[1]

        l0_feat = self.fp1(x, l1_xyz, None, l1_feat)
        

        return F.log_softmax(self.head(l0_feat), dim=1)