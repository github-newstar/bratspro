from __future__ import annotations

import torch
import torch.nn as nn

class ConvertToMultiChannelBasedOnBratsClasses:
    """
    Convert segmentation labels to BraTS multi-channel format.
    
    Target format (3 channels):
    - Channel 0: Whole Tumor (WT) = labels 1 + 2 + 3
    - Channel 1: Tumor Core (TC) = labels 1 + 3
    - Channel 2: Enhancing Tumor (ET) = label 3
    
    Original labels must be remapped to:
    0: background
    1: NETC (Necrotic Tumor Core)
    2: SNFH (Peritumoral Edema)
    3: ET (Enhancing Tumor)
    """

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image: (C, H, W, D) image tensor - passed through
            label: (H, W, D) integer label tensor
            
        Returns:
            image: unchanged
            label: (3, H, W, D) binary tensor
        """
        # Ensure label matches expected shape (H, W, D)
        if label.dim() == 4:
            label = label.squeeze(0)
            
        result = []
        
        # Channel 0: Whole Tumor (1 | 2 | 3)
        wt = (label == 1) | (label == 2) | (label == 3)
        result.append(wt)
        
        # Channel 1: Tumor Core (1 | 3)
        tc = (label == 1) | (label == 3)
        result.append(tc)
        
        # Channel 2: Enhancing Tumor (3)
        et = (label == 3)
        result.append(et)
        
        # Stack to (3, H, W, D) and convert to float
        label_mc = torch.stack(result, dim=0).float()
        
        return image, label_mc

    def __repr__(self) -> str:
        return "ConvertToMultiChannelBasedOnBratsClasses()"
