#!/bin/sh
# The two models vork-faces uses, from OpenCV Zoo, checked by their SHA-256:
#   YuNet (face detection, MIT): face_detection_yunet_2023mar.onnx
#   SFace (face recognition, Apache-2.0): face_recognition_sface_2021dec.onnx
# Into the directory given (default: this one).
set -e
D=${1:-$(dirname "$0")}
Z=https://github.com/opencv/opencv_zoo/raw/main/models
curl -fsSL -o "$D/yunet.onnx" $Z/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -fsSL -o "$D/sface.onnx" $Z/face_recognition_sface/face_recognition_sface_2021dec.onnx
cd "$D"
sha256sum -c <<SUMS
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  yunet.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  sface.onnx
SUMS
