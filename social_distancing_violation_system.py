from config import Config
import scipy.spatial.distance as dst
import matplotlib.pyplot as plt
import numpy as np
import threading
import logging
import time
import cv2
import os
from deep_sort_realtime.deepsort_tracker import DeepSort
from common import BoundingBox, COCO, BirdEyeView

if Config.LOGGING:
    logging.basicConfig(filename=Config.LOG_PATH, level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(process)d - %(message)s', filemode="a")
else:
    logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(process)d - %(message)s',level=logging.DEBUG)

BLUR_ENABLED = False
tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, max_iou_distance=0.7)

class Model:
    def __init__(self, weight_path, config_path, coconames_path, cuda_enabled = False) -> None:
        """
        Set model object instance attribute
        """
        self.weight_path = weight_path
        self.config_path = config_path
        self.coconames_path = coconames_path
        self.cuda_enabled = cuda_enabled

        """
        Initialize model object
        """
        self.object_label = self.get_object_label_list()
        self.network = self.get_dnn_network_layer()
        self.set_preferable_backend_and_target()

    def get_object_label_list(self) -> list:
        with open(self.coconames_path, "r") as f:
            label_list = [line.strip() for line in f.readlines()]
        return label_list

    def get_dnn_network_layer(self):
        return cv2.dnn.readNet(self.weight_path, self.config_path)

    def get_network_layers_name(self):
        pre_layer_names = self.network.getLayerNames()
        return [pre_layer_names[i[0] - 1] for i in self.network.getUnconnectedOutLayers()]

    def set_preferable_backend_and_target(self):
        if self.cuda_enabled:
            self.get_dnn_network_layer().setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.get_dnn_network_layer().setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            logging.info(f"Setting up preferable backend and target to CUDA")
        else:
            self.get_dnn_network_layer().setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.get_dnn_network_layer().setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            logging.info(f"Setting up preferable backend and target to CPU")

class MainCtrl:
    def __init__(self) -> None:
        logging.info(f"Loading video source")

        #Experimental start================
        # url   = "https://youtu.be/osaJ2oaOiV8?t=7"
        # video = pafy.new(url)
        # best  = video.getbest(preftype="webm")
        # self.video =  cv2.VideoCapture(best.url)
        #Experimental end================

        self.video = cv2.VideoCapture(os.path.join(os.getcwd(), Config.FOLDERNAME, Config.VIDEONAME))
        self.model = Model(Config.WEIGHT_ABS_PATH, Config.CFG_ABS_PATH, Config.LABELS_ABS_PATH, cuda_enabled=False)
        self.start_frame_time = 0
        self.selected_coordinate = []
        self.window_text = "SODV: Social Distancing Violation System"

    def draw_object_bounding_box(self, frame, bbox: BoundingBox):
        if bbox.is_violate == BoundingBox.VIOLATE:
            color = Config.RED
        else:
            color = Config.BLACK

        # BBOX blurring ---- start
        if BLUR_ENABLED:
            frame_h, frame_w = frame.shape[:2]
            xmin = max(0, int(bbox.xmin))
            ymin = max(0, int(bbox.ymin))
            xmax = min(frame_w, int(bbox.xmax))
            ymax = min(frame_h, int(bbox.ymax))

            # Skip invalid bounding box
            if xmin >= xmax or ymin >= ymax:
                return

            bbox_roi = frame[ymin:ymax, xmin:xmax]

            # Skip empty ROI
            if bbox_roi is None or bbox_roi.size == 0:
                return

            blurred_frame = cv2.GaussianBlur(bbox_roi, (17, 17), 30)
            frame[ymin:ymax, xmin:xmax] = blurred_frame
        # BBOX blurring ---- end
        
        cv2.rectangle(frame, (bbox.xmin, bbox.ymin), (bbox.xmax, bbox.ymax), color, 1, cv2.LINE_AA)

        logging.debug("min = ({0}, {1}) max = ({2}, {3}) IsViolate = {4}".format(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax, bbox.is_violate))



    def draw_object_type_confidence(self, frame, bbox: BoundingBox, percentage):
        # PERCENTAGE_TEXT = "ID{} person {}%".format(bbox.tracked_id, int(percentage*100))
        # label_size, _ = cv2.getTextSize(PERCENTAGE_TEXT, cv2.FONT_HERSHEY_DUPLEX, 0.3, 1)
        # ylabel = max(bbox.ymin - 10, label_size[1])
        # cv2.putText(frame, PERCENTAGE_TEXT, (bbox.xmin - 10, ylabel - label_size[1]), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLUE, 1, cv2.LINE_AA)

        PERCENTAGE_TEXT = "{} {}%".format("person", int(percentage*100))
        ID_TEXT = "ID{}".format(bbox.tracked_id)
        
        # Draw person % at the top-left
        label_size, _ = cv2.getTextSize(PERCENTAGE_TEXT, cv2.FONT_HERSHEY_DUPLEX, 0.3, 1)
        ylabeltop = max(bbox.ymin - 5, label_size[1])
        cv2.putText(frame, PERCENTAGE_TEXT, (bbox.xmin, ylabeltop), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLUE, 1, cv2.LINE_AA)
        
        # Draw ID at the bottom-left
        xbottom = bbox.xmin + 5
        ybottom = bbox.ymax - 5
        cv2.putText(frame, ID_TEXT, (xbottom, ybottom), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.WHITE, 1, cv2.LINE_AA)

    def draw_object_violation_status(self, frame, bbox: BoundingBox):
        if bbox.is_violate == BoundingBox.VIOLATE:
            text = "NG".upper()
            font_color = Config.ORANGE
            backgroud_color = Config.RED
        else:
            text = "OK".upper()
            font_color = Config.GREEN
            backgroud_color = Config.BLACK
        
        label_size, base_line = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.3, 1)
        padding = 2

        cv2.rectangle(
            frame,
            (bbox.xmin, bbox.ymin),
            (bbox.xmin + label_size[0] + padding * 2, bbox.ymin + label_size[1] + base_line + padding),
            backgroud_color, cv2.FILLED)

        cv2.putText(
            frame,
            text,
            (bbox.xmin + padding, bbox.ymin + label_size[1]),
            cv2.FONT_HERSHEY_DUPLEX,
            0.3,
            font_color,
            1,
            cv2.LINE_AA)

    def draw_pairwise_bbox_distance_line(self, frame, bbox_new: BoundingBox, bbox_old: BoundingBox):
        cv2.line(
            frame, 
            (bbox_new.get_groundplane_center_point()[0], bbox_new.get_groundplane_center_point()[1]), 
            (bbox_old.get_groundplane_center_point()[0], bbox_old.get_groundplane_center_point()[1]), 
            Config.YELLOW, 
            1, 
            cv2.LINE_AA)

        cv2.arrowedLine(
            frame, 
            (bbox_new.get_groundplane_center_point()[0], bbox_new.get_groundplane_center_point()[1]), 
            (bbox_old.get_groundplane_center_point()[0], bbox_old.get_groundplane_center_point()[1]), 
            Config.YELLOW, 
            1, 
            cv2.LINE_AA)

        cv2.arrowedLine(
            frame,
            (bbox_old.get_groundplane_center_point()[0], bbox_old.get_groundplane_center_point()[1]), 
            (bbox_new.get_groundplane_center_point()[0], bbox_new.get_groundplane_center_point()[1]),            
            Config.YELLOW, 
            1, 
            cv2.LINE_AA)

    def draw_current_frame_legend(self, frame, bbox_list: BoundingBox):

        high_count = 0
        low_count = 0
        total_detected = 0
        for i, bbox in enumerate(bbox_list):
            total_detected += 1
            if bbox.is_violate == BoundingBox.VIOLATE:
                high_count += 1
            else:
                low_count += 1

        LINE = "--"
        HIGHRISK_TEXT = "HIGH RISK: {} people".format(high_count)
        LOWRISK_TEXT = "LOW RISK: {} people".format(low_count)
        TOTAL_TEXT = "SUM of DETECTED: {} people".format(total_detected)
        HEADER_CONTAINER = [(13, 5), (170, 25)]
        CONTENT_CONTAINER = [(HEADER_CONTAINER[0][0], HEADER_CONTAINER[1][1]), (HEADER_CONTAINER[1][0], HEADER_CONTAINER[1][1] + 55)]
        cv2.rectangle(frame, HEADER_CONTAINER[0], HEADER_CONTAINER[1], Config.BLACK, cv2.FILLED)
        cv2.rectangle(frame, CONTENT_CONTAINER[0], CONTENT_CONTAINER[1], Config.GREY, cv2.FILLED)
        label_size, _  = cv2.getTextSize(LINE, cv2.FONT_HERSHEY_DUPLEX, 0.3, 1)

        line_h_xmax = max(CONTENT_CONTAINER[0][0] + 4, label_size[0])
        cv2.putText(frame, LINE, (CONTENT_CONTAINER[0][0] + 4, CONTENT_CONTAINER[0][1] + 13), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.RED, 1, cv2.LINE_AA)
        cv2.putText(frame, HIGHRISK_TEXT, (line_h_xmax + label_size[0], CONTENT_CONTAINER[0][1] + 13), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLUE, 1, cv2.LINE_AA)

        line_l_xmax = max(CONTENT_CONTAINER[0][0] + 4, label_size[0])
        cv2.putText(frame, LINE, (CONTENT_CONTAINER[0][0] + 4, CONTENT_CONTAINER[0][1] + 27), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLACK, 1, cv2.LINE_AA)
        cv2.putText(frame, LOWRISK_TEXT, (line_l_xmax + label_size[0], CONTENT_CONTAINER[0][1] + 27), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLUE, 1, cv2.LINE_AA)

        cv2.putText(frame, TOTAL_TEXT, (CONTENT_CONTAINER[0][0] + 4, CONTENT_CONTAINER[0][1] + 41), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.BLUE, 1, cv2.LINE_AA)

    def get_roi_frame(self, frame, coordinate: list[tuple]):
        mask = np.zeros(frame.shape, dtype=np.uint8)
        polygon = np.array([coordinate], dtype=np.int32)
        num_frame_channels = frame.shape[2]
        mask_ignore_color = (255,) * num_frame_channels
        cv2.fillPoly(mask, polygon, mask_ignore_color)
        masked_frame = cv2.bitwise_and(frame, mask)
        return masked_frame
    
    def draw_roi_frame(self, frame, coordinate: list[tuple]):
        # frame_overlay = frame.copy()
        frame_overlay = self.frame_copy
        polygon = np.array([coordinate], dtype=np.int32)
        cv2.fillPoly(frame_overlay, polygon, (0, 255, 255))
        alpha = 0.3
        output_frame = cv2.addWeighted(frame_overlay, alpha, frame, 1 - alpha, 0)
        return output_frame

    def window_mouse_click_event(self, event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selected_coordinate.append((x, y))
            COORDINATE_TEXT = "{0}, {1}".format(x, y)  
            print(COORDINATE_TEXT)
            cv2.putText(self.coordinate_frame, COORDINATE_TEXT, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.3, Config.YELLOW, 1, cv2.LINE_AA)
            cv2.imshow(self.window_text, self.coordinate_frame)

        if event == cv2.EVENT_RBUTTONDOWN:
            self.selected_coordinate.clear()

            window_names = ["Bird Eye View", "Bird Eye View Vertical", "Bird Eye View Inversed"]
            for j, win_name in enumerate(window_names):
                cv2.destroyWindow(win_name)

    def get_current_fps(self):
        current_frame_time = time.perf_counter()
        fps = 1 / (current_frame_time - self.start_frame_time)
        self.start_frame_time = current_frame_time
        return int(fps)

    def main(self):
        bev = None
        while (self.video.isOpened()):
            b_frame_exist, frame = self.video.read()

            # if len(self.selected_coordinate) < 4:
            #     self.coordinate_frame = frame
            #     cv2.setMouseCallback(self.window_text, self.window_mouse_click_event)

            # if len(self.selected_coordinate) >= 4:
            #     self.frame_copy = frame.copy()
            #     if len(self.selected_coordinate) == 4:
            #         self.draw_bird_eye_view(frame, self.selected_coordinate)
            #     frame = self.get_roi_frame(frame, self.selected_coordinate)
            
            cv2.setMouseCallback(self.window_text, self.window_mouse_click_event)
            if len(self.selected_coordinate) >= 4:
                self.frame_copy = frame.copy()
                if bev is None:
                    bev = BirdEyeView(self.selected_coordinate)
                # frame = self.get_roi_frame(frame, self.selected_coordinate)

            if len(self.selected_coordinate) < 4:
                self.coordinate_frame = frame

            if b_frame_exist:
                '''
                Resize the frame for the object prediction
                '''
                frame_resized = cv2.resize(frame, (416, 416))
            else:
                break

            blob = cv2.dnn.blobFromImage(frame_resized, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            self.model.network.setInput(blob)
            layer_output_list = self.model.network.forward(self.model.get_network_layers_name())

            clustered_bounding_box_list = list()
            confidence_list = list()
            current_frame_height, current_frame_width, _ = frame.shape

            for _, layer_output in enumerate(layer_output_list):
                for _, detection in enumerate(layer_output):
                    score_list = detection[5:]
                    object_class_num = np.argmax(score_list)
                    object_confidence = score_list[object_class_num]

                    if object_class_num != COCO.PERSON: 
                        continue

                    if object_confidence > Config.MIN_CONFIDENCE:

                        clustered_object_bounding_box_center_axis_x = int(detection[0] * current_frame_width)
                        clustered_object_bounding_box_center_axis_y = int(detection[1] * current_frame_height)

                        clustered_object_bounding_box_width = int(detection[2] * current_frame_width)
                        clustered_object_bounding_box_height = int(detection[3] * current_frame_height)

                        clustered_object_bounding_box_minimum_axis_x = int(clustered_object_bounding_box_center_axis_x - clustered_object_bounding_box_width / 2)
                        clustered_object_bounding_box_minimum_axis_y = int(clustered_object_bounding_box_center_axis_y - clustered_object_bounding_box_height / 2)

                        clustered_bounding_box_list.append(
                            [clustered_object_bounding_box_minimum_axis_x, 
                             clustered_object_bounding_box_minimum_axis_y, 
                             clustered_object_bounding_box_width, 
                             clustered_object_bounding_box_height])
                        
                        confidence_list.append(float(object_confidence))

            """
             Apply non-max suppression (NMS) for the clustered detected object class bbox
            """
            active_detected_bounding_box_list = list()
            processed_detected_bounding_box_list = list()
            nms_index_list = cv2.dnn.NMSBoxes(clustered_bounding_box_list, confidence_list, Config.MIN_CONFIDENCE, Config.NMS_THRESHOLD)
            nms_index_list = set([i[0] for i in nms_index_list])
            deepsort_detections = []
            for i, clustered_bounding_box in enumerate(clustered_bounding_box_list):
                
                if i in nms_index_list:
                    x, y, width, height = clustered_bounding_box                    
                    # --- STEP 2: REFORMAT FOR DEEPSORT INPUT REQUIREMENT ---
                    deepsort_detections.append(([x, y, width, height], confidence_list[i], object_class_num))

            # --- STEP 3: UPDATE DEEPSORT ENGINE ---
            # Global 'tracker' processes raw pixel updates for re-identification signatures
            tracks = tracker.update_tracks(deepsort_detections, frame=frame)

            # --- STEP 3: PARSE VALID DEEPSORT TRACKS ---
            tracks_confidence_list = list()
            for track in tracks:
                # Skip tracks that haven't been seen enough frames to confirm stability
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                class_label = track.get_det_class()
                track_confidence = track.det_conf
                
                # Get bounding box coordinates in format [xmin, ymin, xmax, ymax]
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)

                
                bounding_box_new = BoundingBox(x1, y1, (x2-x1), (y2-y1), BoundingBox.NON_VIOLATE, tracked_id = track_id, label = class_label)
                active_detected_bounding_box_list.append(bounding_box_new)
                tracks_confidence_list.append(track_confidence)             

                for j, bounding_box_old in enumerate(processed_detected_bounding_box_list):

                    bounding_box_new_ground_plane_center_point = bounding_box_new.get_groundplane_center_point()
                    bounding_box_old_ground_plane_center_point = bounding_box_old.get_groundplane_center_point()

                    if dst.euclidean(
                        list([bounding_box_new_ground_plane_center_point[0], bounding_box_new_ground_plane_center_point[1]]),
                        list([bounding_box_old_ground_plane_center_point[0], bounding_box_old_ground_plane_center_point[1]])) <= Config.DISTANCE:

                        bounding_box_new.is_violate = BoundingBox.VIOLATE
                        bounding_box_old.is_violate = BoundingBox.VIOLATE
                        self.draw_pairwise_bbox_distance_line(frame, bounding_box_new, bounding_box_old)
                        break
                processed_detected_bounding_box_list.append(bounding_box_new)

                # self.draw_object_bounding_box(frame, BoundingBox(x1, y1, (x2-x1), (y2-y1), BoundingBox.NON_VIOLATE))


                
            for i, bounding_box in enumerate(active_detected_bounding_box_list):
                print(bounding_box.tracked_id, tracks_confidence_list[i])

                if tracks_confidence_list[i] == None:
                    continue
                    
                self.draw_object_bounding_box(frame, bounding_box)
                self.draw_object_type_confidence(frame, bounding_box, tracks_confidence_list[i]) #*confidence_list[i]
                self.draw_object_violation_status(frame, bounding_box)
            
            if bev is not None and len(self.selected_coordinate) >= 4:
                bev_frame = bev.draw_birdeyeview(active_detected_bounding_box_list, self.frame_copy)
                cv2.imshow("Bird Eye View", bev_frame)

            # if bev is not None and len(self.selected_coordinate) >= 4:
            #     frame = self.draw_roi_frame(frame, self.selected_coordinate)

            self.draw_current_frame_legend(frame, active_detected_bounding_box_list)
            
            cv2.namedWindow(self.window_text, cv2.WINDOW_NORMAL)
            cv2.imshow(self.window_text, frame)
             
            if cv2.waitKey(1) & 0xFF == ord('q') or cv2.getWindowProperty(self.window_text, cv2.WND_PROP_VISIBLE) < 1:
                break

    def __del__(self) -> None:
        self.video.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    app = MainCtrl()
    app.main()