# from ultralytics.engine.predictor import BasePredictor
# from ultralytics.models.yolo.detect.predict import DetectionPredictor
# from ultralytics.engine.results import Results
# from ultralytics.utils import DEFAULT_CFG, LOGGER, SETTINGS, callbacks, ops
# from ultralytics.utils.plotting import Annotator, colors, save_one_box
# from ultralytics.utils.torch_utils import smart_inference_mode
# from ultralytics.utils.files import increment_path
# from ultralytics.utils.checks import check_imgsz, check_imshow, check_yaml
# from ultralytics.data import load_inference_source
# from ultralytics.data.augment import LetterBox, classify_transforms
# from ultralytics.cfg import get_cfg, get_save_dir
# from ultralytics.trackers import track
# from ultralytics import YOLO

from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMenu
from PySide6.QtGui import QImage, QPixmap, QColor
from PySide6.QtCore import QTimer, QThread, Signal, QObject, QPoint, Qt
from ui.CustomMessageBox import MessageBox
from ui.home import Ui_MainWindow
from UIFunctions import *

from collections import defaultdict
from pathlib import Path
from utils.capnums import Camera
from utils.rtsp_win import Window

import numpy as np
import threading
import traceback
import time
import json
import torch
import sys
import cv2
import os

class MainWindow(QMainWindow, Ui_MainWindow):
    main2yolo_begin_sgl = Signal()  # 主视窗向 YOLO 实例发送执行信号

    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)

        # 基本介面设置
        self.setupUi(self)
        self.setAttribute(Qt.WA_TranslucentBackground)  # 圆角透明
        self.setWindowFlags(Qt.FramelessWindowHint)  # 设置窗口标志: 隐藏窗口边框
        UIFuncitons.uiDefinitions(self)  # 自定义介面定义

        # 初始页面
        self.task = ""
        self.PageIndex = 1
        self.content.setCurrentIndex(self.PageIndex)
        self.pushButton_detect.clicked.connect(self.button_detect)
        self.pushButton_pose.clicked.connect(self.button_pose)
        self.pushButton_classify.clicked.connect(self.button_classify)
        self.pushButton_segment.clicked.connect(self.button_segment)
        # self.pushButton_track.setEnabled(False)

        self.src_file_button.setEnabled(False)
        self.src_cam_button.setEnabled(False)
        self.src_rtsp_button.setEnabled(False)
        ####################################image or video####################################
        # 显示模块阴影
        UIFuncitons.shadow_style(self, self.Class_QF, QColor(162, 129, 247))
        UIFuncitons.shadow_style(self, self.Target_QF, QColor(251, 157, 139))
        UIFuncitons.shadow_style(self, self.Fps_QF, QColor(170, 128, 213))
        UIFuncitons.shadow_style(self, self.Model_QF, QColor(64, 186, 193))



        self.Qtimer_ModelBox = QTimer(self)  # 定时器: 每 2 秒监控模型文件的变化
        self.Qtimer_ModelBox.timeout.connect(self.ModelBoxRefre)
        self.Qtimer_ModelBox.start(2000)

        # 模型参数
        self.model_box.currentTextChanged.connect(self.change_model)
        self.iou_spinbox.valueChanged.connect(
            lambda x: self.change_val(x, "iou_spinbox")
        )  # iou 文本框
        self.iou_slider.valueChanged.connect(
            lambda x: self.change_val(x, "iou_slider")
        )  # iou 滚动条
        self.conf_spinbox.valueChanged.connect(
            lambda x: self.change_val(x, "conf_spinbox")
        )  # conf 文本框
        self.conf_slider.valueChanged.connect(
            lambda x: self.change_val(x, "conf_slider")
        )  # conf 滚动条
        self.speed_spinbox.valueChanged.connect(
            lambda x: self.change_val(x, "speed_spinbox")
        )  # speed 文本框
        self.speed_slider.valueChanged.connect(
            lambda x: self.change_val(x, "speed_slider")
        )  # speed 滚动条

        # 提示窗口初始化
        self.Class_num.setText("--")
        self.Target_num.setText("--")
        self.fps_label.setText("--")
        self.Model_name.setText(self.select_model)

        # 选择检测来源
        self.src_file_button.clicked.connect(self.open_src_file)  # 选择本地文件
        self.src_rtsp_button.clicked.connect(
            lambda: self.show_status("The function has not yet been implemented.")
        )  # 选择 RTSP

        # 开始测试按钮
        self.run_button.clicked.connect(self.run_or_continue)  # 暂停/开始
        self.stop_button.clicked.connect(self.stop)  # 终止

        # 其他功能按钮
        self.save_res_button.toggled.connect(self.is_save_res)  # 保存图片选项
        self.save_txt_button.toggled.connect(self.is_save_txt)  # 保存标签选项
        ####################################image or video####################################

        ####################################camera####################################
        self.cam_data = np.array([])
        # 显示cam模块阴影
        UIFuncitons.shadow_style(self, self.Class_QF_cam, QColor(162, 129, 247))
        UIFuncitons.shadow_style(self, self.Target_QF_cam, QColor(251, 157, 139))
        UIFuncitons.shadow_style(self, self.Fps_QF_cam, QColor(170, 128, 213))
        UIFuncitons.shadow_style(self, self.Model_QF_cam, QColor(64, 186, 193))

        # # YOLO-v8-cam线程
        # self.yolo_predict_cam = YoloPredictor()  # 创建 YOLO 实例
        # self.select_model_cam = self.model_box_cam.currentText()  # 默认模型

        # self.yolo_thread_cam = QThread()  # 创建 YOLO 线程
        # self.yolo_predict_cam.yolo2main_pre_img.connect(
        #     lambda c: self.cam_show_image(c, self.pre_cam)
        # )
        # self.yolo_predict_cam.yolo2main_res_img.connect(
        #     lambda c: self.cam_show_image(c, self.res_cam)
        # )
        # self.yolo_predict_cam.yolo2main_status_msg.connect(
        #     lambda c: self.cam_show_status(c)
        # )
        # self.yolo_predict_cam.yolo2main_fps.connect(
        #     lambda c: self.fps_label_cam.setText(c)
        # )
        # self.yolo_predict_cam.yolo2main_class_num.connect(
        #     lambda c: self.Class_num_cam.setText(str(c))
        # )
        # self.yolo_predict_cam.yolo2main_target_num.connect(
        #     lambda c: self.Target_num_cam.setText(str(c))
        # )
        # # self.yolo_predict_cam.yolo2main_progress.connect(lambda c: self.progress_bar_cam.setValue(c))
        # self.yolo_predict_cam.yolo2main_progress.connect(
        #     self.progress_bar_cam.setValue
        # )
        # self.main2yolo_begin_sgl.connect(self.yolo_predict_cam.run)
        # self.yolo_predict_cam.moveToThread(self.yolo_thread_cam)

        self.Qtimer_ModelBox_cam = QTimer(self)  # 定时器: 每 2 秒监控模型文件的变化
        self.Qtimer_ModelBox_cam.timeout.connect(self.ModelBoxRefre)
        self.Qtimer_ModelBox_cam.start(2000)

        # cam模型参数
        self.model_box_cam.currentTextChanged.connect(self.cam_change_model)
        self.iou_spinbox_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "iou_spinbox_cam")
        )  # iou 文本框
        self.iou_slider_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "iou_slider_cam")
        )  # iou 滚动条
        self.conf_spinbox_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "conf_spinbox_cam")
        )  # conf 文本框
        self.conf_slider_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "conf_slider_cam")
        )  # conf 滚动条
        self.speed_spinbox_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "speed_spinbox_cam")
        )  # speed 文本框
        self.speed_slider_cam.valueChanged.connect(
            lambda c: self.cam_change_val(c, "speed_slider_cam")
        )  # speed 滚动条

        # 提示窗口初始化
        self.Class_num_cam.setText("--")
        self.Target_num_cam.setText("--")
        self.fps_label_cam.setText("--")
        self.Model_name_cam.setText(self.select_model_cam)

        # 选择检测来源
        self.src_cam_button.clicked.connect(self.cam_button)  # 选择摄像机

        # 开始测试按钮
        self.run_button_cam.clicked.connect(self.cam_run_or_continue)  # 暂停/开始
        self.stop_button_cam.clicked.connect(self.cam_stop)  # 终止

        # 其他功能按钮
        self.save_res_button_cam.toggled.connect(self.cam_is_save_res)  # 保存图片选项
        self.save_txt_button_cam.toggled.connect(self.cam_is_save_txt)  # 保存标签选项
        ####################################camera####################################

        self.ToggleBotton.clicked.connect(
            lambda: UIFuncitons.toggleMenu(self, True)
        )  # 左侧导航按钮

        # 初始化
        self.load_config()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    Home = MainWindow()
    # 创建相机线程
    # camera_thread = CameraThread()
    # camera_thread.imageCaptured.connect(Home.cam_data)
    # camera_thread.start()
    Home.show()
    sys.exit(app.exec())