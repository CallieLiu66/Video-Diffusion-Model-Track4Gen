from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.utils import BaseOutput
from unet_spatio_temporal_condition import (
    UNetSpatioTemporalConditionModel,
    UNetSpatioTemporalConditionOutput
)
from refiner import Refiner
import os
import matplotlib.pyplot as plt

@dataclass
class Track4GenUnetOutput(BaseOutput):
    """
    Track4GenUnet output
    
    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_frames, num_channels, height, width)`):
            Hidden states from the model's last layer
        refined_features (`torch.Tensor`):
            Features from the third decoder block (upsampling block) processed through refiner network
    """
    sample: torch.Tensor = None
    refined_features: torch.Tensor = None


class Track4GenUnet(UNetSpatioTemporalConditionModel):
    """
    Extended spatio-temporal conditional UNet model, based on standard UNetSpatioTemporalConditionModel
    with added functionality to extract third decoder block features.

    Inherits all functionality from UNetSpatioTemporalConditionModel, additionally returns third upsampling layer features.
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialization method, directly calls parent constructor

        Parameters identical to UNetSpatioTemporalConditionModel
        """
        super().__init__(*args, **kwargs)
        self.num_up_block_feature = 2  # Index of up block to extract features from
        self.raw_features_channels = 640  # Number of channels in raw features
        self.refiner = Refiner(in_channels=self.raw_features_channels, kernel_size=3)
        self.zero_conv = nn.Conv2d(self.raw_features_channels, self.raw_features_channels, kernel_size=1)
        nn.init.zeros_(self.zero_conv.weight)  # Initialize to 0
        nn.init.zeros_(self.zero_conv.bias)  

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        added_time_ids: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[Track4GenUnetOutput, UNetSpatioTemporalConditionOutput, Tuple]:
        """
        Track4GenUnet forward method

        Args:
            sample (`torch.Tensor`):
                Noisy input tensor with shape `(batch, num_frames, channel, height, width)`
            timestep (`torch.Tensor` or `float` or `int`):
                Denoising timestep
            encoder_hidden_states (`torch.Tensor`):
                Encoder hidden states with shape `(batch, sequence_length, cross_attention_dim)`
            added_time_ids: (`torch.Tensor`):
                Additional time ids with shape `(batch, num_additional_ids)`
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return Track4GenUnetOutput instead of regular tuple
        Returns:
            `Track4GenUnetOutput` or `tuple`:
                Returns Track4GenUnetOutput,
                containing sample and raw_features and predict track
        """
        # 1. Time embedding processing
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            is_mps = sample.device.type == "mps"
            if isinstance(timestep, float):
                dtype = torch.float32 if is_mps else torch.float64
            else:
                dtype = torch.int32 if is_mps else torch.int64
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        # Broadcast to batch dimension
        batch_size, num_frames = sample.shape[:2]
        timesteps = timesteps.expand(batch_size)

        t_emb = self.time_proj(timesteps)
        t_emb = t_emb.to(dtype=sample.dtype)
        emb = self.time_embedding(t_emb)

        # Add additional time embeddings
        time_embeds = self.add_time_proj(added_time_ids.flatten())
        time_embeds = time_embeds.reshape((batch_size, -1))
        time_embeds = time_embeds.to(emb.dtype)
        aug_emb = self.add_embedding(time_embeds)
        emb = emb + aug_emb

        # Flatten batch and frames dimensions
        # sample: [batch, frames, channels, height, width] -> [batch * frames, channels, height, width]
        sample = sample.flatten(0, 1)
        # Repeat embeddings num_frames times
        # emb: [batch, channels] -> [batch * frames, channels]
        emb = emb.repeat_interleave(num_frames, dim=0)
        # encoder_hidden_states: [batch, 1, channels] -> [batch * frames, 1, channels]
        encoder_hidden_states = encoder_hidden_states.repeat_interleave(num_frames, dim=0)

        # 2. Preprocessing
        sample = self.conv_in(sample)

        image_only_indicator = torch.zeros(batch_size, num_frames, dtype=sample.dtype, device=sample.device)

        # 3. Encoder (down blocks)
        down_block_res_samples = (sample,)
        for downsample_block in self.down_blocks:
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                    image_only_indicator=image_only_indicator,
                )
            else:
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    image_only_indicator=image_only_indicator,
                )

            down_block_res_samples += res_samples

        # 4. Middle block
        sample = self.mid_block(
            hidden_states=sample,
            temb=emb,
            encoder_hidden_states=encoder_hidden_states,
            image_only_indicator=image_only_indicator,
        )

        # 5. Decoder (up blocks) - Extract third decoder block features here
        raw_features = None
        refined_features = None

        for i, upsample_block in enumerate(self.up_blocks):
            res_samples = down_block_res_samples[-len(upsample_block.resnets):]
            down_block_res_samples = down_block_res_samples[:-len(upsample_block.resnets)]

            if hasattr(upsample_block, "has_cross_attention") and upsample_block.has_cross_attention:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    encoder_hidden_states=encoder_hidden_states,
                    image_only_indicator=image_only_indicator,
                )
            else:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    image_only_indicator=image_only_indicator,
                )
            # print(f"i({i}): ( sample ): {list(sample.shape)}, ( res_samples ): {list(res_samples[0].shape)}")

            if i == self.num_up_block_feature:
                raw_features = sample  # Preserve raw features (with gradients), consider cloning if needed
                # print(f"( raw_features ): {list(raw_features.shape)}")
                # import pdb; pdb.set_trace()
                refined_features = self.refiner(raw_features)  # For tracking loss
                # Stop-gradient + zero conv feedback
                feedback = self.zero_conv(refined_features.detach())  # zero_conv is nn.Conv2d(..., bias=False), initialized with 0 weights
                sample = sample + feedback  # Residual injection

        # 6. Post-processing
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)

        # 7. Reshape back to original shape
        sample = sample.reshape(batch_size, num_frames, *sample.shape[1:])
        
        # If features were extracted, reshape them too
        if refined_features is not None:
            refined_features = refined_features.reshape(
                batch_size, num_frames, *refined_features.shape[1:]
            )
            
        if not return_dict:
            if refined_features is not None:
                return (sample, refined_features)
            else:
                return (sample,)

        if refined_features is not None:
            return Track4GenUnetOutput(
                sample=sample,
                refined_features=refined_features
            )
        else:
            return UNetSpatioTemporalConditionOutput(sample=sample)


    def predict_target_points(
        self,
        refined_features: torch.Tensor,
        query_points: torch.Tensor,  # (K,3)
        search_radius: Optional[float] = None,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Multi-point version: Predict positions of multiple query points across all frames.

        Parallel computation optimized version, processing batch, frames and query points simultaneously.

        Args:
            refined_features: (B, N, C, H, W)
            query_points: (B, K, 3), each row [frame_idx, x, y], after normalization
            search_radius: Search radius (optional)
            temperature: Soft-argmax temperature (kept for API compatibility, currently unused)

        Returns:
            predicted_points: (B, N, K, 2) normalized coordinates
            visible_mask: (B, N, K) visibility mask
        """
        batch_size, num_frames, C, H, W = refined_features.shape
        if query_points.shape[0] != batch_size:
            raise ValueError(
                f"query_points batch ({query_points.shape[0]}) must match refined_features batch ({batch_size})"
            )

        # 1. Parse query points and frame indices (B, K)
        # Assume all query points in a batch belong to the same frame
        query_frame_indices = query_points[:, :, 0].long() # (B, K)
        first_frame_indices = query_frame_indices[:, 0]    # (B,)
        
        # Verify frame indices are consistent within the same batch
        # (B, K) != (B, 1) -> broadcasting check
        if not (query_frame_indices == first_frame_indices.unsqueeze(1)).all():
             raise ValueError("All query points in a batch must belong to the same frame.")
        
        if first_frame_indices.min() < 0 or first_frame_indices.max() >= num_frames:
             raise ValueError(f"query_frame_idx out of range [0, {num_frames})")

        pts = query_points[..., 1:3] # (B, K, 2)
        xs = pts[..., 0] # (B, K)
        ys = pts[..., 1] # (B, K)

        # 2. Extract features from query frame
        # refined_features: (B, T, C, H, W)
        # Select corresponding frame -> (B, C, H, W)
        batch_indices = torch.arange(batch_size, device=refined_features.device)
        query_frame_features = refined_features[batch_indices, first_frame_indices] 

        # 3. Extract point features (Grid Sample)
        # grid: (B, K, 1, 2)
        grid_x = 2.0 * xs - 1.0
        grid_y = 2.0 * ys - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(2)
        
        # sampled: (B, C, K, 1)
        sampled = F.grid_sample(
            query_frame_features, 
            grid, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        )
        query_features = sampled.squeeze(3).permute(0, 2, 1) # (B, K, C)
        query_features_norm = F.normalize(query_features, dim=2) # (B, K, C)

        # 4. Compute Cost Volume for all frames
        # target: (B, T, C, HW)
        target_features = refined_features.view(batch_size, num_frames, C, -1)
        target_features_norm = F.normalize(target_features, dim=2)

        # query: (B, K, C) -> (B, 1, K, C)
        # target: (B, T, C, HW)
        # matmul: (B, 1, K, C) @ (B, T, C, HW) -> (B, T, K, HW)
        cost_flat = torch.matmul(
            query_features_norm.unsqueeze(1),
            target_features_norm
        ) 
        
        # Restore spatial dimensions -> (B, T, K, H, W)
        cost_volumes = cost_flat.view(batch_size, num_frames, -1, H, W)

        # 5. Apply Search Radius (Optional)
        if search_radius is not None:
            feat_radius = search_radius
            radius_sq = feat_radius ** 2
            
            # (B, T, K)
            flat_max_indices = torch.argmax(cost_flat, dim=-1)
            center_y = flat_max_indices // W
            center_x = flat_max_indices % W
            
            # Grid (H, W)
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=cost_volumes.device),
                torch.arange(W, device=cost_volumes.device),
                indexing='ij'
            )
            
            # Calculate distance mask
            # grid: (1, 1, 1, H, W)
            # center: (B, T, K, 1, 1) dist_sq: (B, T, K, H, W)
            dist_sq = (grid_x.view(1, 1, 1, H, W) - center_x.unsqueeze(-1).unsqueeze(-1))**2 + \
                      (grid_y.view(1, 1, 1, H, W) - center_y.unsqueeze(-1).unsqueeze(-1))**2
            
            mask_tensor = dist_sq <= radius_sq # (B, T, K, H, W)
            cost_volumes = cost_volumes.masked_fill(~mask_tensor, -1e9)

        # 6. Soft-Argmax
        # (B, T, K, HW)
        cost_scaled = cost_volumes.flatten(3) # (B, T, K, H, W) -> (B, T, K, H*W)
        weights = F.softmax(cost_scaled, dim=-1).view(batch_size, num_frames, -1, H, W) # (B, T, K, H*W) ->softmax (B, T, K, H, W)
        # save_vis(weights[0,0,...].squeeze(0).squeeze(0).detach().cpu().numpy(), "debug_pred", file_prefix="weight")
        # save_vis(cost_volumes[0,0,...].squeeze(0).squeeze(0).detach().cpu().numpy(), "debug_pred", file_prefix="cost_volumes")
        # (1, 1, 1, H, W)
        y_coords = torch.linspace(0, 1, H, device=refined_features.device).view(1, 1, 1, H, 1)
        x_coords = torch.linspace(0, 1, W, device=refined_features.device).view(1, 1, 1, 1, W)
        
        pred_x = (weights * x_coords).sum(dim=(-2, -1)) # (B, T, K)
        pred_y = (weights * y_coords).sum(dim=(-2, -1))
        
        predicted_points_tensor = torch.stack([pred_x, pred_y], dim=-1) # (B, T, K, 2)

        # 7. Compute Visibility
        # Max value in spatial dim
        max_vals, _ = cost_scaled.max(dim=-1) # (B, T, K)
        visible_mask = max_vals >= 0.6

        return predicted_points_tensor, visible_mask
    
def save_vis(data, folder_name, file_prefix="vis"):
    """
    Visualize and save (K, H, W) data.

    Args:
        data (torch.Tensor or np.ndarray): Shape (K, H, W).
        folder_name (str): Save folder path.
        file_prefix (str): Prefix for saved filenames, e.g., 'weight', 'cost_vol', etc.
                           Final filename: {folder_name}/{file_prefix}_{k}.png
    """
    print(f"================ debug =====================")
    # 1. Ensure folder exists
    os.makedirs(folder_name, exist_ok=True)
    
    # 2. Convert to Numpy
    if isinstance(data, torch.Tensor):
        img_data = data.detach().cpu().numpy()
    else:
        img_data = data
        
    if img_data.ndim != 3:
        raise ValueError(f"Input data should be 3D (K, H, W), but got {img_data.shape}")

    num_samples = img_data.shape[0]
    print(f"Saving {num_samples} images to {folder_name}/, prefix: {file_prefix} ...")

    for k in range(num_samples):
        plt.figure(figsize=(6, 5))
        
        # Plot
        im = plt.imshow(img_data[k], cmap='viridis', origin='upper')
        plt.colorbar(im)
        plt.title(f'{file_prefix} - Index: {k}')
        
        # 3. Dynamically build filename
        # Suggest adding :03d formatting, so filenames are xxx_000.png, xxx_001.png
        # Convenient for viewing in order in folder, avoids disorder like 1, 10, 11... 2
        # Using zero-padded numbering for proper file sorting
        filename = f"{file_prefix}_{k:03d}.png" 
        save_path = os.path.join(folder_name, filename)
        
        plt.savefig(save_path, bbox_inches='tight', dpi=100)
        plt.close()

    print("Save completed.")

# --- Usage Example ---
# Call like this in your code:

if __name__ == '__main__':
    track4gen_unet = Track4GenUnet.from_pretrained("stabilityai/stable-video-diffusion-img2vid-xt", subfolder="unet", low_cpu_mem_usage=False)
    device = 'cuda:0'
    track4gen_unet.eval()
    track4gen_unet.to(device)

    # sample = torch.randn(2, 24, 8, 40, 72).to(device)
    # timestep = 0.
    # encoder_hidden_states = torch.randn(2, 1, 1024).to(device)
    # added_time_ids = torch.randn(2, 3).to(device)
    # out, refined_features = track4gen_unet.forward(sample, timestep, encoder_hidden_states, added_time_ids)

    refined_features = torch.randn(1, 24, 640, 40, 72).to(device)

    query_points = torch.rand(1, 10, 3).to(device)
    query_points[:,:,0] = 0
    predicted_points, predicted_visibility = track4gen_unet.predict_target_points(
            refined_features=refined_features,
            query_points=query_points,
            search_radius=35, 
        )