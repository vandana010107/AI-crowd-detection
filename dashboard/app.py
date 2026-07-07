from flask import Flask, render_template, Response
import cv2
import os
from flask import jsonify
import json

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# Open your video
camera = cv2.VideoCapture("videos/crowd.mp4")

def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        else:

            ret, buffer = cv2.imencode('.jpg', frame)

            frame = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame +
                b'\r\n'
            )

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )
@app.route("/live_frame")
def live_frame():
    from flask import send_file

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    image_path = os.path.join(
        base_dir,
        "output",
        "live_frame.jpg"
    )

    print("Looking for:", image_path)

    if os.path.exists(image_path):
        return send_file(image_path, mimetype="image/jpeg")

    return "No Frame Available"
@app.route("/live_data")
def live_data():

    with open("output/live_data.json","r") as f:
        data=json.load(f)

    return jsonify(data)

if __name__ == "__main__":
    app.run(debug=True)