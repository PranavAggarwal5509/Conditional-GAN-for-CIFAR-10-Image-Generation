# Conditional-GAN-for-CIFAR-10-Image-Generation
🎨 Conditional GAN on CIFAR-10

A Conditional Generative Adversarial Network (cGAN) built using TensorFlow/Keras to generate class-conditioned images from the CIFAR-10 dataset.

This project demonstrates how GANs can learn to generate realistic 32×32 color images conditioned on class labels such as airplanes, cats, and ships.

📚 Overview

This project implements a Conditional GAN (cGAN) that allows the generator to produce images conditioned on specific class labels.
The CIFAR-10 dataset is used, which contains 60,000 images from 10 object categories.

The model consists of:

🧠 Generator: Generates 32×32×3 RGB images conditioned on class labels.

🔍 Discriminator: Evaluates image authenticity (real vs. fake) along with the class label.

⚙️ Combined model: Trains the generator to fool the discriminator while maintaining class relevance.

🧩 Architecture
🧬 Generator

Input: Latent vector (100-dim noise) + one-hot encoded class label

Layers: Dense → Reshape → Conv2DTranspose ×2 → Conv2D

Activation: LeakyReLU and tanh

Output: 32×32×3 RGB image (normalized to [-1, 1])

🧱 Discriminator

Input: Image + class label (embedded into spatial map)

Layers: Conv2D → LeakyReLU → Dropout → BatchNorm → Flatten → Dense

Output: Probability (Real or Fake)

Activation: Sigmoid

🧮 Dataset

CIFAR-10 contains 10 classes:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

Each image is 32×32×3 (RGB).
Images are normalized to [-1, 1] for better GAN performance.

🚀 Training

The training loop alternates between:

Discriminator Training — on real and fake (generated) images.

Generator Training — to fool the discriminator by producing realistic images.

Generated samples are saved every few epochs for visual progress tracking.

train(generator, discriminator, combined, epochs=10000, batch_size=128, sample_interval=200)

🖼️ Sample Outputs

During training, the script automatically generates sample images saved as:

cifar10_cgan_epoch_50.png
cifar10_cgan_epoch_100.png
...


Each image grid shows examples for 10 classes (2×5 layout).

Example (after several epochs):

airplane	automobile	bird	cat	deer
🛩️	🚗	🐦	🐱	🦌
🐕	🐸	🐴	🚢	🚛
🛠️ Requirements

Install dependencies with:

pip install tensorflow numpy matplotlib

📂 File Structure
├── cifar10_cgan.py           # Main script containing model and training logic
├── cifar10_cgan_epoch_50.png # Example generated samples
├── README.md                 # Project documentation
└── requirements.txt          # (Optional) Dependency list

⚙️ Hyperparameters
Parameter	Value
Latent dimension	100
Batch size	128
Optimizer	Adam (lr=0.0002, β1=0.5)
Epochs	Customizable
Classes	10 (CIFAR-10)
🧠 Concepts Used

Generative Adversarial Networks (GANs)

Conditional GAN (cGAN)

Label Embedding

Feature Upsampling with Conv2DTranspose

Image Normalization

Mini-batch Training

📈 Results

The model successfully learns to generate class-specific images after sufficient training epochs.

Conditioning significantly improves generation quality over vanilla GANs.
