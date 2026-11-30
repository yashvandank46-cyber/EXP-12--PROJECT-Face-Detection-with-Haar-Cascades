# Image Processing using OpenCV – ROI Segmentation, Handwriting Detection and Object Detection

## Aim

To write a Python program using OpenCV and Matplotlib to perform the following image processing operations:

i) Perform ROI (Region of Interest) segmentation in an image using Bitwise AND.

ii) Perform handwriting detection in an image using Canny Edge Detection and Contours.

iii) Perform object detection with labels in an image using the MobileNet-SSD pretrained DNN model.

## Software Required

- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- NumPy library (`numpy`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) ROI Segmentation in an Image using Bitwise AND

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Read the input image using `cv2.imread()`.
- Step 3: Convert the image from BGR to RGB using `cv2.cvtColor()` and display the original image.
- Step 4: Define the ROI coordinates using array slicing.
- Step 5: Create a blank mask using `np.zeros_like()` with the same dimensions as the original image.
- Step 6: Place the extracted ROI onto the blank mask.
- Step 7: Perform Bitwise AND operation using `cv2.bitwise_and()` between the original image and the mask.
- Step 8: Convert the segmented ROI image from BGR to RGB.
- Step 9: Display the segmented ROI using `plt.imshow()`.

### II) Handwriting Detection in an Image

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Read the input image using `cv2.imread()` and convert it from BGR to RGB.
- Step 3: Display the original image using Matplotlib.
- Step 4: Convert the input image into grayscale using `cv2.cvtColor()`.
- Step 5: Apply Gaussian Blur using `cv2.GaussianBlur()` with a 5×5 kernel to reduce noise.
- Step 6: Apply Canny Edge Detection using `cv2.Canny()` with threshold values 50 and 150.
- Step 7: Find contours in the edge-detected image using `cv2.findContours()`.
- Step 8: Filter contours based on area greater than 50 pixels.
- Step 9: Draw bounding rectangles around the detected contours using `cv2.rectangle()`.
- Step 10: Convert the result image from BGR to RGB and display the handwriting detection result using Matplotlib.

### III) Object Detection with Labels in an Image using MobileNet-SSD

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Load the pretrained MobileNet-SSD model using the configuration file (`deploy.prototxt`) and weights file (`mobilenet_iter_73000.caffemodel`).
- Step 3: Define the class labels for the 20 object categories.
- Step 4: Read the input image using `cv2.imread()` and obtain its height and width.
- Step 5: Convert the image from BGR to RGB for displaying with Matplotlib.
- Step 6: Create a blob from the input image using `cv2.dnn.blobFromImage()` with size 300×300.
- Step 7: Set the input blob to the network using `net.setInput()` and perform forward propagation using `net.forward()`.
- Step 8: Extract the confidence score and class index from the detection results.
- Step 9: Apply a confidence threshold of 0.5 to identify valid detections.
- Step 10: Calculate the bounding box coordinates and draw rectangles around detected objects using `cv2.rectangle()`.
- Step 11: Display the detected object labels using `cv2.putText()`.
- Step 12: Display the final object detection result using `plt.imshow()`.

## Program:
Done By : YASHVANDAN K
<BR>
Reg No : 212225100060
```
import cv2
import numpy as np
import matplotlib.pyplot as plt


# I) ROI Segmentation in an Image using Bitwise AND

image = cv2.imread('smple.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Perform bitwise AND operation
segmented_roi = cv2.bitwise_and(image, mask)

# Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# II) Handwriting Detection in an Image

image = cv2.imread('smple.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Apply Canny edge detection
edges = cv2.Canny(blurred_image, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Find contours in the edged image
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Filter contours based on area and draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image, (x, y), (x + w, y + h), (0, 255, 0), 2
        )

# Display handwriting detection result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()


# III) Object Detection with Labels using MobileNet-SSD

config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Load the pretrained MobileNet-SSD model
net = cv2.dnn.readNet(weights, config_file)

# Define class labels
class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'person',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}

# Read the image
image = cv2.imread('smple.jpeg')
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)

# Set the model input and perform detection
net.setInput(blob)
detections = net.forward()

# Process detections
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        # Draw rectangles and labels
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Display object detection result
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Output : 

### ROI Segmentation in an Image using Bitwise AND

#### Orginal Image 
<img width="477" height="528" alt="image" src="https://github.com/user-attachments/assets/0833da98-1e7f-465a-89f7-c5a731213d9c" />

#### Segmented ROI
<img width="402" height="497" alt="image" src="https://github.com/user-attachments/assets/4d2fcd79-e9db-4bc5-87d1-2cfd804446e1" />

### Handwriting Detection in an Image

#### Orginal Image
<img width="416" height="510" alt="image" src="https://github.com/user-attachments/assets/ad2dca01-2547-463e-bd76-e9a36b8d810e" />

#### Canny Edge Detection
<img width="438" height="500" alt="image" src="https://github.com/user-attachments/assets/cf16157b-a681-467b-8ef5-61cbf7e3d746" />

#### Handwriting Detection
<img width="421" height="517" alt="image" src="https://github.com/user-attachments/assets/ef82f9a8-fa48-4605-b9bd-12c3958ec9ac" />





## Result

Thus, ROI segmentation using Bitwise AND, handwriting detection using Canny Edge Detection and Contours, and object detection with labels using the MobileNet-SSD pretrained DNN model were successfully performed using OpenCV and Matplotlib.
