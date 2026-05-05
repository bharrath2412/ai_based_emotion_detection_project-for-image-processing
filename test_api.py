"""Quick test: POST a synthetic face image to /api/analyse-image"""
import cv2, numpy as np, json, urllib.request, os

# Create a synthetic face
img = np.ones((200, 200, 3), np.uint8) * 180
cv2.ellipse(img, (100, 100), (70, 85), 0, 0, 360, (220, 200, 180), -1)
cv2.circle(img, (75, 80),  12, (50, 50, 50), -1)
cv2.circle(img, (125, 80), 12, (50, 50, 50), -1)
cv2.ellipse(img, (100, 140), (30, 15), 0, 0, 180, (150, 80, 80), -1)
cv2.imwrite("test_face.jpg", img)

boundary = "boundary12345"
with open("test_face.jpg", "rb") as f:
    img_data = f.read()

header = (
    "--" + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"file\"; filename=\"test_face.jpg\"\r\n"
    "Content-Type: image/jpeg\r\n\r\n"
).encode()
footer = ("\r\n--" + boundary + "--\r\n").encode()
body = header + img_data + footer

req = urllib.request.Request(
    "http://localhost:8000/api/analyse-image",
    data=body,
    headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
)
try:
    resp = urllib.request.urlopen(req, timeout=15)
    result = json.loads(resp.read())
    print("SUCCESS - faces:", result["count"])
    if result["count"] > 0:
        print("Primary emotion:", result["faces"][0]["prediction"]["primary"]["emotion"])
    else:
        print("No face detected in synthetic image (API responded OK - no crash!)")
except Exception as e:
    print("ERROR:", e)
finally:
    if os.path.exists("test_face.jpg"):
        os.remove("test_face.jpg")
