import numpy as np
import urllib
import cv2
import json
from utils.augmentations import letterbox

class BrailleUtils:
    """
    A utility class for handling Braille character conversion, YOLO detection box processing,
    and image preprocessing.
    """

    def __init__(self, braille_map_path="braille_map.json"):
        """
        Initialize the utility class.

        Args:
            braille_map_path (str): Path to the JSON file containing the Braille mapping.
        """
        self.braille_map_path = braille_map_path
        self.braille_map = self._load_braille_map()

    def _load_braille_map(self):
        """
        Load the Braille mapping from the JSON file.

        Returns:
            dict: A dictionary containing the Braille mapping.
        """
        try:
            with open(self.braille_map_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"Braille map file not found at {self.braille_map_path}")

    def convert_to_braille_unicode(self, str_input):
        """
        Convert a string input to its Braille Unicode representation.

        Args:
            str_input (str): The input string to convert.

        Returns:
            str: The Braille Unicode representation.
        """
        return self.braille_map.get(str_input, "")

    def order_points(self, pts):
        """
        Order points in top-left, top-right, bottom-right, bottom-left order.
        """
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def four_point_transform(self, image, pts):
        """
        Obtain a consistent perspective view of the image.
        """
        rect = self.order_points(pts)
        (tl, tr, br, bl) = rect

        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")

        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
        return warped

    def correct_perspective(self, image):
        """
        Detects the document contour and applies perspective transform to deskew/straighten the image.
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(gray, 75, 200)

            cnts = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cnts = cnts[0] if len(cnts) == 2 else cnts[1]
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

            screenCnt = None
            for c in cnts:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    screenCnt = approx
                    break

            if screenCnt is not None:
                warped = self.four_point_transform(image, screenCnt.reshape(4, 2))
                return warped
            else:
                # Fallback: Simple rotation correction if no quad found
                # This is a basic implementation using minAreaRect
                coords = np.column_stack(np.where(edged > 0))
                if len(coords) > 0:
                    angle = cv2.minAreaRect(coords)[-1]
                    if angle < -45:
                        angle = -(90 + angle)
                    else:
                        angle = -angle
                    
                    (h, w) = image.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    return rotated
                return image
        except Exception as e:
            print(f"Error in perspective correction: {e}")
            return image

    def parse_xywh_and_class(self, boxes):
        """
        Process YOLO detection boxes and group them by line based on y-coordinate.

        Args:
            boxes (torch.Tensor): A tensor containing the detection boxes.

        Returns:
            list: A list of grouped boxes sorted by y-coordinate and then x-coordinate.
        """
        # Convert YOLO boxes to NumPy array
        new_boxes = np.zeros(boxes.shape)
        new_boxes[:, :4] = boxes.xywh.cpu().numpy()  # First 4 channels are xywh
        new_boxes[:, 4] = boxes.conf.cpu().numpy()  # 5th channel is confidence
        new_boxes[:, 5] = boxes.cls.cpu().numpy()  # 6th channel is class index

        # Sort boxes by y-coordinate
        new_boxes = new_boxes[new_boxes[:, 1].argsort()]

        # Compute threshold to break lines
        y_threshold = np.mean(new_boxes[:, 3]) // 2
        boxes_diff = np.diff(new_boxes[:, 1])
        threshold_index = np.where(boxes_diff > y_threshold)[0]

        # Group boxes by line based on threshold index
        boxes_clustered = np.split(new_boxes, threshold_index + 1)
        boxes_return = []

        for cluster in boxes_clustered:
            # Sort each cluster by x-coordinate
            cluster = cluster[cluster[:, 0].argsort()]
            boxes_return.append(cluster)

        return boxes_return

    @staticmethod
    def load_image(image, new_shape=640):
        """
        Preprocess an image for YOLO detection.

        Args:
            image (np.ndarray): The input image as a NumPy array.
            new_shape (int): The target shape for resizing.

        Returns:
            tuple: Preprocessed image and the original image.
        """
        original_image = image.copy()
        image = letterbox(original_image, new_shape=new_shape, stride=32)[0]

        # Convert BGR to RGB and adjust dimensions for YOLO input
        image = image[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
        image = np.ascontiguousarray(image)
        return image, original_image

    @staticmethod
    def urls_to_image(image_url):
        """
        Load an image from a URL or a local file path.

        Args:
            image_url (str): The image URL or local path.

        Returns:
            np.ndarray: Loaded image as a NumPy array.
        """
        try:
            if image_url.startswith("http"):
                req = urllib.request.urlopen(image_url)
                arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
                image = cv2.imdecode(arr, -1)
                return image
            else:
                image = cv2.imread(image_url)
                return image
        except Exception as e:
            print("Error occurred:", e)
            return None
