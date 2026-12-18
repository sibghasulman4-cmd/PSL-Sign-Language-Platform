import os
raw_dir = 'data/raw'
for sign in sorted(os.listdir(raw_dir)):
    sign_path = os.path.join(raw_dir, sign)
    if os.path.isdir(sign_path):
        print(f"{sign}: {len(os.listdir(sign_path))} samples")