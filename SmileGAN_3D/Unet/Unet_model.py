import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
  def __init__(self, in_channels, out_channels):
    super(DoubleConv, self).__init__()
    self.conv = nn.Sequential (
        nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_channels, out_channels, 3, 1, 1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True)
    )

  def forward(self, x):
    return self.conv(x) 
  

# features must be a list of ints --> list of features for conv layers
class Unet_Encoder(nn.Module):
  def __init__(self, in_channels, out_channels, features=[16, 32, 64, 128], verbose=False):
    super(Unet_Encoder, self).__init__()
    self.verbose = verbose
    self.encode_layers = nn.ModuleList()
    self.pool_layers = nn.ModuleList()

    for feature in features:
      self.encode_layers.append(DoubleConv(in_channels, feature))
      self.pool_layers.append(nn.MaxPool3d(kernel_size=2))
      in_channels = feature

    self.final_conv = nn.Conv3d(features[-1], out_channels, kernel_size=1)

  def forward(self, x) -> tuple[torch.Tensor, list[torch.Tensor]]:
      skip_connections = []

      for i in range(len(self.encode_layers)):
          x = self.encode_layers[i](x)
          if self.verbose:
              print(f"[Encoder] After DoubleConv {i}: {x.shape}")

          skip_connections.append(x)
          x = self.pool_layers[i](x)
          if self.verbose:
              print(f"[Encoder] After MaxPool {i}: {x.shape}")

      x = self.final_conv(x)
      if self.verbose:
          print(f"[Encoder] After Final Conv: {x.shape}")

      skip_connections = skip_connections[::-1]  # reverse for decoder
      return x, skip_connections
     
  

class Unet_Decoder(nn.Module):
    def __init__(self, out_channels, features=[16, 32, 64, 128], verbose=False):
        super(Unet_Decoder, self).__init__()
        self.verbose = verbose
        self.decode_layers = nn.ModuleList()

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.buff_layer = nn.Conv3d(1, features[-1], kernel_size=1)

        for feature in reversed(features):
          self.decode_layers.append(nn.ConvTranspose3d(feature*2, feature, 2, 2, bias=False))
          self.decode_layers.append(DoubleConv(feature*2, feature))

        self.final_out = nn.Conv3d(features[0], out_channels, kernel_size=1)


    def forward(self, x, skip_connections: list[torch.Tensor]) -> torch.Tensor:
        x = self.buff_layer(x)
        x = self.bottleneck(x)
        if self.verbose:
            print(f"[Decoder] After bottleneck layer: {x.shape}")

        for idx in range(0, len(self.decode_layers), 2):
            x = self.decode_layers[idx](x)
            skip = skip_connections[idx // 2]
            if self.verbose:
                print(f"[Decoder] Upsampled x: {x.shape}, Skip: {skip.shape}")

            # Ensure spatial sizes match (in case of rounding issues from pooling)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])

            x = torch.cat((skip, x), dim=1)
            x = self.decode_layers[idx + 1](x)
            if self.verbose:
                print(f"[Decoder] After DoubleConv {idx // 2}: {x.shape}")

        x = self.final_out(x)
        if self.verbose:
            print(f"[Decoder] Final output shape: {x.shape}")
        return x
    
    
class Unet(nn.Module): 
   def __init__(self, in_channels, out_channels, features=[16, 32, 64, 128], verbose=False):
      super(Unet, self).__init__()
      #Encoder part 
      self.encoder_block = Unet_Encoder(in_channels, out_channels, features, verbose=verbose)
      #Decoder part
      self.decoder_block = Unet_Decoder(out_channels, features, verbose=verbose)

   def forward(self, x: torch.Tensor) -> torch.Tensor:
       x, skip_connections = self.encoder_block(x)
       prediction = self.decoder_block(x, skip_connections)
       return prediction
 

def weights_init(m):
    if isinstance(m, nn.Conv3d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm3d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.1)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def define_Linear_Unet(in_channels, out_channels, verbose=False):
  netE = Unet(in_channels, out_channels, verbose=verbose)
  netE.apply(weights_init)
  return netE

