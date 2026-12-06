from fastapi.testclient import TestClient
from backend.main import app
from backend.inference.types import Prediction

def test_health_and_models():
    client=TestClient(app); assert client.get("/health").status_code==200; assert len(client.get("/models").json()["models"])==4
def test_bad_image():
    client=TestClient(app); response=client.post("/predict",files={"file":("x.txt",b"bad","text/plain")})
    assert response.status_code==400

def test_cors_allows_vite_frontend():
    response=TestClient(app).options('/predict', headers={'Origin':'http://127.0.0.1:5173','Access-Control-Request-Method':'POST'})
    assert response.status_code == 200
    assert response.headers.get('access-control-allow-origin') == 'http://127.0.0.1:5173'

def test_prediction_response_shape(monkeypatch):
    from PIL import Image
    import io
    def fake_predict(image, detector, device, threshold):
        return Prediction(detector=detector, device=device, image_width=image.width, image_height=image.height)
    monkeypatch.setattr('backend.main.engine.predict', fake_predict)
    data=io.BytesIO(); Image.new('RGB',(12,8),'white').save(data,'PNG')
    response=TestClient(app).post('/predict', files={'file':('sample.png',data.getvalue(),'image/png')}, data={'detector':'ssd300','device':'cpu'})
    assert response.status_code == 200
    payload=response.json()
    assert payload['detector']=='ssd300' and payload['plate_count']==0 and payload['detections']==[]
