import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import math
import scipy.ndimage


def calculate_mse(img1, img2):
    err = np.sum((img1.astype("float") - img2.astype("float")) ** 2)
    err /= float(img1.shape[0] * img1.shape[1] * img1.shape[2])
    return err

def calculate_psnr(img1, img2):
    mse = calculate_mse(img1, img2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

def calculate_correlation(img1, img2):
    flat1 = img1.flatten().astype("float")
    flat2 = img2.flatten().astype("float")
    return np.corrcoef(flat1, flat2)[0, 1]

def calculate_entropy(img):
    histogram, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    prob = histogram / np.sum(histogram)
    entropy = -np.sum(prob * np.log2(prob + 1e-10))
    return entropy


image_path = r"C:\Users\emadm\Downloads\p1\Screenshot 2025-12-10 170722.png"

try:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((256, 256)) 
    img_array = np.array(img)
except:
    print("Image not found. Generating Dummy Image.")
    img_array = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)



# --- Algo 1: Chaotic Logistic Map (Noise Attack) ---
def chaotic_keygen(length, r=3.99, x0=0.5):
    key = np.zeros(length)
    x = x0
    for i in range(length):
        x = r * x * (1 - x)
        key[i] = x
    return np.floor(key * 256).astype(np.uint8)

def chaotic_encrypt(img):
    flat = img.flatten()
    key = chaotic_keygen(len(flat))
    enc = np.bitwise_xor(flat, key)
    return enc.reshape(img.shape), key

def chaotic_decrypt(enc, key):
    flat = enc.flatten()
    dec = np.bitwise_xor(flat, key)
    return dec.reshape(enc.shape)

chaotic_enc, chaotic_key = chaotic_encrypt(img_array)
chaotic_dec = chaotic_decrypt(chaotic_enc, chaotic_key)

# Attack: Noise 
noise = np.random.randint(-50, 50, img_array.shape)
chaotic_attacked_enc = np.clip(chaotic_enc.astype(int) + noise, 0, 255).astype(np.uint8)
chaotic_attack_res = chaotic_decrypt(chaotic_attacked_enc, chaotic_key)


# --- Algo 2: Arnold Cat Map (Crop Attack) ---
def arnold_encrypt(img, iterations=15):
    h, w, c = img.shape
    n = h 
    new_img = np.copy(img)
    for _ in range(iterations):
        old_img = np.copy(new_img)
        for x in range(n):
            for y in range(n):
                new_x = (x + y) % n
                new_y = (x + 2*y) % n
                new_img[new_x, new_y] = old_img[x, y]
    return new_img

def arnold_decrypt(img, iterations=15):
    h, w, c = img.shape
    n = h
    new_img = np.copy(img)
    for _ in range(iterations):
        old_img = np.copy(new_img)
        for x in range(n):
            for y in range(n):
                new_x = (2*x - y) % n
                new_y = (-x + y) % n
                new_img[new_x, new_y] = old_img[x, y]
    return new_img

arnold_iter = 20
arnold_enc = arnold_encrypt(img_array, arnold_iter)
arnold_dec = arnold_decrypt(arnold_enc, arnold_iter)

# Attack: Crop
arnold_attacked_enc = arnold_enc.copy()
h, w, _ = arnold_attacked_enc.shape
arnold_attacked_enc[h//4:3*h//4, w//4:3*w//4, :] = 0 
arnold_attack_res = arnold_decrypt(arnold_attacked_enc, arnold_iter)


# --- Algo 3: Block Scrambling (Blur Attack) ---
def block_encrypt(img, block_size=32):
    h, w, c = img.shape
    h_new = (h // block_size) * block_size
    w_new = (w // block_size) * block_size
    img_crop = img[:h_new, :w_new, :]
    
    blocks = []
    for i in range(0, h_new, block_size):
        for j in range(0, w_new, block_size):
            blocks.append(img_crop[i:i+block_size, j:j+block_size])
    
    np.random.seed(999) 
    perm = np.random.permutation(len(blocks))
    shuffled_blocks = [blocks[i] for i in perm]
    
    enc_img = np.zeros_like(img_crop)
    idx = 0
    for i in range(0, h_new, block_size):
        for j in range(0, w_new, block_size):
            enc_img[i:i+block_size, j:j+block_size] = shuffled_blocks[idx]
            idx += 1
    return enc_img, perm, (h_new, w_new)

def block_decrypt(enc, perm, shape, block_size=32):
    h, w = shape
    blocks = []
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            blocks.append(enc[i:i+block_size, j:j+block_size])
            
    original_blocks = [None] * len(blocks)
    for i, p in enumerate(perm):
        original_blocks[p] = blocks[i]
        
    dec_img = np.zeros_like(enc)
    idx = 0
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            dec_img[i:i+block_size, j:j+block_size] = original_blocks[idx]
            idx += 1
    return dec_img

block_enc, block_perm, block_shape = block_encrypt(img_array)
block_dec = block_decrypt(block_enc, block_perm, block_shape)

# Attack: Blur
block_attacked_enc = scipy.ndimage.uniform_filter(block_enc, size=5)
block_attack_res = block_decrypt(block_attacked_enc, block_perm, block_shape)



# 4. (Performance Metrics)

def print_metrics(title, original, attacked_result):
    mse = calculate_mse(original, attacked_result)
    psnr = calculate_psnr(original, attacked_result)
    corr = calculate_correlation(original, attacked_result)
    ent_orig = calculate_entropy(original)
    ent_att = calculate_entropy(attacked_result)
    
    print(f"{title}:")
    print(f"  MSE: {mse:.2f}")
    print(f"  PSNR: {psnr:.2f} dB")
    print(f"  Correlation: {corr:.4f}")
    print(f"  Original Entropy: {ent_orig:.4f}")
    print(f"  Attacked Entropy: {ent_att:.4f}")
    print("")

print("\n" + "="*40)
print("PERFORMANCE METRICS (AFTER ATTACKS)")
print("="*40)

print_metrics("CHAOTIC MAP (NOISE ATTACK)", img_array, chaotic_attack_res)
print_metrics("ARNOLD MAP (CROP ATTACK)", img_array, arnold_attack_res)
img_block_ref = img_array[:block_shape[0], :block_shape[1]]
print_metrics("BLOCK SCRAMBLE (BLUR ATTACK)", img_block_ref, block_attack_res)



plt.figure(figsize=(16, 10))

images_list = [
    # Row 1: Chaotic Map
    ("CHAOTIC Encrypted", chaotic_enc),
    ("CHAOTIC Decrypted Before Attack", chaotic_dec),
    ("CHAOTIC Attack (Noise) ", chaotic_attacked_enc),
    ("CHAOTIC MAP Decrypted After Attack", chaotic_attack_res),

    # Row 2: Arnold Cat Map
    ("ARNOLD Encrypted", arnold_enc),
    ("ARNOLD Decrypted Before Attack", arnold_dec),
    ("ARNOLD Attack (Crop) ", arnold_attacked_enc),
    ("ARNOLD Decrypted After Attack", arnold_attack_res),

    # Row 3: Block Scramble
    ("BLOCK SCRAMBLING Encrypted", block_enc),
    ("BLOCK SCRAMBLING Decrypted Before Attack", block_dec),
    ("BLOCK SCRAMBLING Attack (Blur) ", block_attacked_enc),
    ("BLOCK SCRAMBLING Decrypted After Attack", block_attack_res)
]

for i, (title, img_data) in enumerate(images_list, 1):
    plt.subplot(3, 4, i)
    plt.imshow(img_data)
    plt.title(title, fontsize=10, fontweight='bold')
    plt.axis('off')

plt.tight_layout()
plt.show()
