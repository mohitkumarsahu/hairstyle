import requests
import os
import io
from PIL import Image
import base64

def verify_size():
    url = "http://127.0.0.1:8100/hairstyle"
    image_path = "input_test.png"
    
    if not os.path.exists(image_path):
        print(f"Test image {image_path} not found.")
        return

    files = {'image': open(image_path, 'rb')}
    data = {
        'style_desc': 'subtle variant',
        'hair_color': 'keep original',
        'intensity': 'subtle tweak',
        'style_direction': 'textured'
    }
    
    try:
        print("Testing 512x512 generation...")
        response = requests.post(url, files=files, data=data)
        if response.status_code == 200:
            res_data = response.json()
            img_data = base64.b64decode(res_data['image'])
            img = Image.open(io.BytesIO(img_data))
            print(f"Success! Generated image size: {img.size}")
            if img.size == (512, 512):
                print("Size verification PASSED.")
            else:
                print("Size verification FAILED.")
        else:
            print(f"Failed with status code {response.status_code}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    verify_size()
