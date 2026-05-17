import requests, os

url = 'http://127.0.0.1:8080/api/predict'
image_path = 'dataset/no/No11.jpg'
if not os.path.exists(image_path):
    raise FileNotFoundError(image_path)
with open(image_path, 'rb') as f:
    files = {'file': ('No11.jpg', f, 'image/jpeg')}
    data = {'model': 'Random Forest'}
    response = requests.post(url, files=files, data=data)
    print('status', response.status_code)
    print(response.text)
