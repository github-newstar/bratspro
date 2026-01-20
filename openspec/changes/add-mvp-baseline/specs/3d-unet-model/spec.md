## ADDED Requirements

### Requirement: 3D U-Net Architecture
The system SHALL implement an encoder-decoder 3D U-Net model for brain tumor segmentation.

#### Scenario: 模型初始化
- **GIVEN** 配置参数: in_channels=4, out_channels=3, init_features=32
- **WHEN** 创建 `UNet3D` 模型实例
- **THEN** 模型应可成功初始化
- **AND** 参数量应在25-35M范围内

#### Scenario: 前向传播形状验证
- **GIVEN** 输入张量形状为 (B, 4, 128, 128, 128)
- **WHEN** 执行 `model(input)`
- **THEN** 输出张量形状应为 (B, 3, 128, 128, 128)
- **AND** 输出值应在未经过softmax的logits范围内

### Requirement: Encoder Structure
The encoder MUST contain 4 downsampling layers, each using dual 3×3×3 convolutions and 2×2×2 max pooling.

#### Scenario: 编码器通道数
- **WHEN** 查看编码器各层
- **THEN** 通道数应为 [32, 64, 128, 256]
- **AND** 每层包含两个3×3×3卷积层
- **AND** 每层后接2×2×2最大池化

#### Scenario: 特征图尺寸下采样
- **GIVEN** 输入尺寸为 128×128×128
- **WHEN** 通过编码器第1层
- **THEN** 特征图尺寸变为 64×64×64
- **WHEN** 通过编码器第4层
- **THEN** 特征图尺寸变为 8×8×8

### Requirement: Decoder Structure
The decoder MUST contain 4 upsampling layers, each using transpose convolution or upsampling + convolution.

#### Scenario: 解码器通道数
- **WHEN** 查看解码器各层
- **THEN** 通道数应为 [256, 128, 64, 32]
- **AND** 每层包含两个3×3×3卷积层
- **AND** 每层使用2×2×2上采样

#### Scenario: 跳跃连接特征融合
- **WHEN** 解码器层接收编码器特征和上采样特征
- **THEN** 特征应在通道维度拼接
- **AND** 拼接后通道数应为两者之和

### Requirement: Bottleneck Layer
The bottleneck layer MUST process the deepest features between encoder and decoder.

#### Scenario: 瓶颈层处理
- **GIVEN** 输入特征图形状为 (B, 256, 8, 8, 8)
- **WHEN** 通过瓶颈层
- **THEN** 输出特征图形状应为 (B, 512, 8, 8, 8)
- **AND** 应包含两个3×3×3卷积层

### Requirement: Model Configurability
The model MUST support customization of network depth and width through parameters.

#### Scenario: 自定义特征数
- **GIVEN** init_features=64
- **WHEN** 创建模型
- **THEN** 编码器首层通道数应为64
- **AND** 后续层通道数应按比例缩放

#### Scenario: 自定义输出类别数
- **GIVEN** out_classes=4
- **WHEN** 创建模型
- **THEN** 最终输出通道数应为4
