import logging

logging.basicConfig(level=logging.INFO)
import argparse
import os
import tensorflow as tf
from dequantization_net import Dequantization_net
from linearization_net import Linearization_net
import hallucination_net
from util import apply_rf
import numpy as np
import cv2
import glob
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from typing import List

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)
FLAGS = tf.app.flags.FLAGS
epsilon = 0.001
# ---

parser = argparse.ArgumentParser()
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--ckpt_path_deq', type=str, default="ckpt_deq/model.ckpt-6999")
parser.add_argument('--ckpt_path_lin', type=str, default="ckpt_lin/model.ckpt-13999")
parser.add_argument('--ckpt_path_hal', type=str, default="ckpt_hal/model.ckpt-2999")
parser.add_argument('--test_imgs', type=str, default="./imgs")
parser.add_argument('--output_path', type=str, default="output_hdrs")
ARGS = parser.parse_args()

# ---

_clip = lambda x: tf.clip_by_value(x, 0, 1)


def build_graph(
        ldr,  # [b, h, w, c]
        is_training,
):
    with tf.variable_scope("Dequantization_Net"):
        dequantization_model = Dequantization_net(is_train=is_training)
        C_pred = _clip(dequantization_model.inference(ldr))

    lin_net = Linearization_net()
    pred_invcrf = lin_net.get_output(C_pred, is_training)
    B_pred = apply_rf(C_pred, pred_invcrf)

    thr = 0.12
    alpha = tf.reduce_max(B_pred, reduction_indices=[3])
    alpha = tf.minimum(1.0, tf.maximum(0.0, alpha - 1.0 + thr) / thr)
    alpha = tf.reshape(alpha, [-1, tf.shape(B_pred)[1], tf.shape(B_pred)[2], 1])
    alpha = tf.tile(alpha, [1, 1, 1, 3])
    with tf.variable_scope("Hallucination_Net"):
        net_test, vgg16_conv_layers_test = hallucination_net.model(B_pred, ARGS.batch_size, False)
        y_predict_test = net_test.outputs
        y_predict_test = tf.nn.relu(y_predict_test)
        A_pred = (B_pred) + alpha * y_predict_test


    return A_pred


ldr = tf.placeholder(tf.float32, [None, None, None, 3])
is_training = tf.placeholder(tf.bool)

HDR_out = build_graph(ldr, is_training)


class Tester:
    def __init__(self):
        return

    def test_it(self, path):
        output_paths = []
        ldr_imgs = glob.glob(os.path.join(path, '*.png'))
        ldr_imgs.extend(glob.glob(os.path.join(path, '*.jpg')))
        ldr_imgs = sorted(ldr_imgs)
        for ldr_img_path in ldr_imgs:
            print(ldr_img_path)
            ldr_img = cv2.imread(ldr_img_path)

            ldr_val = np.flip(ldr_img, -1).astype(np.float32) / 255.0

            ORIGINAL_H = ldr_val.shape[0]
            ORIGINAL_W = ldr_val.shape[1]

            """resize to 64x"""
            if ORIGINAL_H % 64 != 0 or ORIGINAL_W % 64 != 0:
                RESIZED_H = int(np.ceil(float(ORIGINAL_H) / 64.0)) * 64
                RESIZED_W = int(np.ceil(float(ORIGINAL_W) / 64.0)) * 64
                ldr_val = cv2.resize(ldr_val, dsize=(RESIZED_W, RESIZED_H), interpolation=cv2.INTER_CUBIC)

            padding = 32
            ldr_val = np.pad(ldr_val, ((padding, padding), (padding, padding), (0, 0)), 'symmetric')

            HDR_out_val = sess.run(HDR_out, {
                ldr: [ldr_val],
                is_training: False,
            })

            HDR_out_val = np.flip(HDR_out_val[0], -1)
            HDR_out_val = HDR_out_val[padding:-padding, padding:-padding]
            if ORIGINAL_H % 64 != 0 or ORIGINAL_W % 64 != 0:
                HDR_out_val = cv2.resize(HDR_out_val, dsize=(ORIGINAL_W, ORIGINAL_H), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(ARGS.output_path, os.path.split(ldr_img_path)[-1][:-3]+'hdr'), HDR_out_val)

            # Tone-map the image
            ldr_image = tone_map_image(HDR_out_val, method='drago', strength=1.5)
            
            # Generate output filename
            output_path = os.path.join(ARGS.output_path, os.path.split(ldr_img_path)[-1][:-3]+'jpg')
            
            # Save tone-mapped image
            cv2.imwrite(output_path, cv2.cvtColor(ldr_image, cv2.COLOR_RGB2BGR))
            
            output_paths.append(str(os.path.join(ARGS.output_path, os.path.split(ldr_img_path)[-1][:-3]+'jpg')))

            #print(HDR_out_val.shape)
            #LDR_in_list.append(LDR_in_val)
            #HDR_out_list.append(HDR_out_val)

        return output_paths

# ---

sess = tf.Session()
restorer0 = tf.train.Saver(var_list=[var for var in tf.get_collection(tf.GraphKeys.VARIABLES) if 'Dequantization_Net' in var.name])
restorer0.restore(sess, ARGS.ckpt_path_deq)
restorer2 = tf.train.Saver(var_list=[var for var in tf.get_collection(tf.GraphKeys.VARIABLES) if 'crf_feature_net' in var.name or 'ae_invcrf_' in var.name])
restorer2.restore(sess, ARGS.ckpt_path_lin)
restorer3 = tf.train.Saver(var_list=[var for var in tf.get_collection(tf.GraphKeys.VARIABLES) if 'Hallucination_Net' in var.name])
restorer3.restore(sess, ARGS.ckpt_path_hal)


tester = Tester()

if not os.path.exists(ARGS.output_path):
    os.makedirs(ARGS.output_path)

# tester.test_it(ARGS.test_imgs)

import shutil
from pathlib import Path

# directory where uploaded files will be saved
input_path = "./save_files"


@app.post("/process_images/")
async def process_images(files: List[UploadFile] = File(...)):
    """
    Process multiple LDR images to create HDR images.
    Expects a list of LDR images as input.
    Returns the processed HDR images.
    """
    if not files:
        return {"error": "No files provided"}

    try:
        save_dir = Path(input_path)
        save_dir.mkdir(parents=True, exist_ok=True)

        print(len(files))
        for upload in files:
            file_path = save_dir / upload.filename
            # write uploaded file to disk using Path.open()
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)
            # close the UploadFile's file object
            try:
                upload.file.close()
            except Exception:
                pass

        # `tester.test_it` expects a directory path (it uses glob), pass as string
        output_paths = tester.test_it(str(save_dir))

        return {"output_files": output_paths}
    except Exception as e:
        # Log stacktrace to stdout/stderr for debugging and return error
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8766, reload=False)