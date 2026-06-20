import numpy as np
import cv2

class BirdEyeView:
    def __init__(self, input_roi_point, bev_size=(500, 900)): #(w,h)
        """
        img_points: 4 points on ground plane in image
        bev_size: (width, height)
        """
        self.bev_width, self.bev_height = bev_size

        input_roi = np.float32([input_roi_point])
        output_roi = np.float32([
            [0, 0],
            [self.bev_width, 0],
            [self.bev_width, self.bev_height],
            [0, self.bev_height]
        ])

        self.matrix = cv2.getPerspectiveTransform(np.float32(input_roi), output_roi)
        self.matrix_inverse = np.linalg.inv(self.matrix)

    # ----------------------------
    # Convert frame point → BEV
    # ----------------------------
    def frame_to_birdeyeview_coordinate(self, bbox_groundplane_cpoint):
        bbox_groundplane_cpoint = np.array([[bbox_groundplane_cpoint]], dtype=np.float32)
        transformed_birdeyeview_cpoint = cv2.perspectiveTransform(bbox_groundplane_cpoint, self.matrix)
        return transformed_birdeyeview_cpoint[0][0]

    # ----------------------------
    # Draw BEV frame
    # ----------------------------
    def draw_birdeyeview(self, detections, frame):
        """
        detections: list of bbox objects
        returns: BEV image
        """
        # bev = np.zeros((self.bev_height, self.bev_width, 3), dtype=np.uint8)

        bev = cv2.warpPerspective(frame, self.matrix, (self.bev_width, self.bev_height), cv2.INTER_LINEAR)

        for bbox in detections:
            # ----------------------------
            # Convert bbox → ground point
            # ----------------------------
            bbox_groundplane_cpoint = np.array(bbox.get_groundplane_center_point(), dtype=np.float32) 
            transformed_birdeyeview_point = self.frame_to_birdeyeview_coordinate(bbox_groundplane_cpoint)

            x, y = int(transformed_birdeyeview_point[0]), int(transformed_birdeyeview_point[1])

            if bbox.is_violate:
                colors = (0, 0, 255)
            else:
                colors = (50, 205, 50)

            # draw point
            cv2.circle(bev, (x, y), 5, colors, -1)

            # draw tracking ID (IMPORTANT PART)
            if bbox.tracked_id is not None:
                cv2.putText(bev, "ID{}".format(str(bbox.tracked_id)), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        return bev