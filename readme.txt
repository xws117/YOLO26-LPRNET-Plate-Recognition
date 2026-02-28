1. GUI的设计
gui的变更需要在home.ui里面进行设计，然后使用pyside6 来重新生成一些内容

2、增加LPRNet的
   首先是调用的链路在  main.py   --->   yolopredict   --->   run方法，在103行左右的位置

   im是前处理后的图片，做的工作是将原始图像转化为tensor， BGR to RGB, BHWC to BCHW, (n, 3, h, w)，然后实现归一化
   im0是原始图像

   preds = self.inference(im, *args, **kwargs)
   preds是一次inference的结果。

   在原始图像上把识别出的内容打印上去

   下面这个方法会把识别的结果打印在原始图像上
   label_str = self.write_results( i, self.results, (p, im, im0) )
   
    然后im0会被替换为self.plotted_img
    if "no detections" in label_str:
        im0 = im0
        pass
    else:
        im0 = self.plotted_img

    
   