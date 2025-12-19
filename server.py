import cv2
import numpy as np
from flask import Flask, Response, request

from faic.Models import Models
from faic.VideoManager import VideoManager

app = Flask(__name__)
models = Models()
vm = VideoManager(models)

@app.route("/embedding/update", methods=["POST"])
def get_embedding():
    if request.method == "POST":
        client_ip = request.remote_addr
        data = request.get_json()
        vm.update_latent(client_ip, data["embed"])

    return {"success": True}


@app.route("/swap/upload", methods=["POST"])
def read_image():
    if request.method == "POST":
        client_ip = request.remote_addr
        data = request.get_data()
        decoded_image = cv2.imdecode(
            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR
        )

        vm.video_q.put((client_ip, decoded_image))

    return {"success": True}


@app.route("/swap/result")
def get_result():
    client_ip = request.remote_addr
    if client_ip in vm.frame_qs and len(vm.frame_qs[client_ip]) > 0:
        img, ellapsed = vm.frame_qs[client_ip].pop(0)

        ret, buffer = cv2.imencode(".jpg", img)
        response = Response(
            response=buffer.tobytes(), status=200, mimetype="image/jpeg"
        )

    else:
        response = Response(status=404)

    return response


if __name__ == "__main__":

    vm.load_models()
    vm.process()

    app.run(port=3030, threaded=True, host="0.0.0.0")
