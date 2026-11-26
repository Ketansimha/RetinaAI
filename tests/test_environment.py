
import torch
import timm

print("=" * 50)
print("RETINAL DISEASE CLASSIFICATION")
print("Environment Test")
print("=" * 50)

# Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("PyTorch Version:", torch.__version__)
print("Device:", device)

# Create Swin Transformer
model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=False,
    num_classes=10
).to(device)

model.eval()

# Generate a sample input image
sample_image = torch.randn(
    1, 3, 224, 224
).to(device)

# Test model inference
with torch.inference_mode():
    output = model(sample_image)

# Count model parameters
parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model: Swin-Tiny Transformer")
print("Input Shape:", sample_image.shape)
print("Output Shape:", output.shape)
print("Total Parameters:", f"{parameters:,}")

assert output.shape == (1, 10), "Unexpected output shape"

print("=" * 50)
print("Environment Test Successful!")
print("=" * 50)
