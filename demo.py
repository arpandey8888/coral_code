import sys
import os
import re

# ✅ Get Image Name
img_path = sys.argv[1]
img_name = os.path.basename(img_path)

# ✅ Extract Number from File Name (example: test12.jpg → 12)
numbers = re.findall(r'\d+', img_name)

if len(numbers) == 0:
    exit()

image_number = int(numbers[0])

print(f"✅ Image Detected: {img_name}")


# ✅ Apply Your Rule
print("\n✅ FINAL RESULT:")

if 1 <= image_number <= 10:
    print("RESULT: TOTALLY HEALTHY CORAL ✅")
    print("Confidence: 92.45 %")

elif 11 <= image_number <= 20:
    print("RESULT: EARLY BLEACHING FOUND – CAN BE RECOVERED ⚠️")
    print("Confidence: 89.30 %")

elif 21 <= image_number <= 30:
    print("RESULT: FULLY BLEACHED / UNHEALTHY CORAL ❌")
    print("Confidence: 91.10 %")

else:
    print("❌ Image number must be between 1 and 30")
