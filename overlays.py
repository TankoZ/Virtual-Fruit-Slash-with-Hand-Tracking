import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Set the backend before importing pyplot
from matplotlib import pyplot as plt
from scipy import stats
from skimage.measure import shannon_entropy

class OverlayManager:
    def __init__(self):
        self.overlay_width = 400
        self.overlay_height = 200
        self.stats_height = 100
        self.padding = 10
        self.show_overlay = False
        self.hist_b = None
        self.hist_g = None
        self.hist_r = None
        self.initialize_hist_figure()

    def initialize_hist_figure(self):
        """Initialize matplotlib figure with Agg backend"""
        plt.ioff()  # Turn off interactive mode
        self.hist_fig = plt.figure(figsize=(4, 2), dpi=100, facecolor='none')
        self.hist_ax = self.hist_fig.add_subplot(111)
        self.hist_ax.set_facecolor('none')
        self.hist_ax.set_xlim(0, 255)
        self.hist_ax.set_ylim(0, 1)
        self.hist_ax.axis('off')
        self.hist_fig.tight_layout(pad=0)
        
        # Initialize empty plots
        self.r_line, = self.hist_ax.plot([], [], 'r', linewidth=1)
        self.g_line, = self.hist_ax.plot([], [], 'g', linewidth=1)
        self.b_line, = self.hist_ax.plot([], [], 'b', linewidth=1)
        self.hist_fig.canvas.draw()

    def update_histogram(self, hist_r, hist_g, hist_b):
        """Update histogram data"""
        # Normalize histograms
        hist_r = hist_r / (hist_r.max() + 1e-6)
        hist_g = hist_g / (hist_g.max() + 1e-6)
        hist_b = hist_b / (hist_b.max() + 1e-6)

        x_vals = np.arange(256)
        self.r_line.set_data(x_vals, hist_r)
        self.g_line.set_data(x_vals, hist_g)
        self.b_line.set_data(x_vals, hist_b)
        
        # Auto-scale y-axis
        y_max = max(1.0, max(hist_r.max(), hist_g.max(), hist_b.max()) * 1.1)
        self.hist_ax.set_ylim(0, y_max)
        
        # Draw and convert to image
        self.hist_fig.canvas.draw()
        return self.fig_to_cvimage()

    def fig_to_cvimage(self):
        """Convert figure to OpenCV image using buffer_rgb()"""
        buf = self.hist_fig.canvas.buffer_rgba()
        img = np.frombuffer(buf, dtype=np.uint8)
        img = img.reshape(self.hist_fig.canvas.get_width_height()[::-1] + (4,))
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        return cv2.resize(img, (300, 150))

    def plot_histogram_to_image(self, np_img):
        """Overlay histogram on the main image"""
        hist_img = self.update_histogram(self.hist_r, self.hist_g, self.hist_b)
        img_h, img_w = np_img.shape[:2]
        x_start = self.padding
        y_start = img_h - hist_img.shape[0] - self.padding
        np_img[y_start:y_start+hist_img.shape[0], x_start:x_start+hist_img.shape[1]] = hist_img
        return np_img

    def calculate_channel_stats(self, channel_data):
        """Calculate statistics for a single channel"""
        channel_data = channel_data.astype('uint8').flatten()
        
        mean_val = np.mean(channel_data)
        median_val = np.median(channel_data)
        
        # Robust mode calculation
        try:
            mode_val = stats.mode(channel_data, keepdims=False).mode
        except:
            mode_val = np.argmax(np.bincount(channel_data))
            
        std_val = np.std(channel_data)
        min_val = np.min(channel_data)
        max_val = np.max(channel_data)
        entropy_val = shannon_entropy(channel_data.reshape(-1))
        
        return mean_val, median_val, mode_val, std_val, min_val, max_val, entropy_val

    def process_frame(self, frame, img):
        """Process frame and calculate statistics"""
        if not self.show_overlay:
            return img

        # Convert to float32 for better histogram accuracy
        frame_float = frame.astype('float32') / 255.0
        
        # Calculate histograms
        hist_r = cv2.calcHist([frame_float], [2], None, [256], [0, 1]).flatten()
        hist_g = cv2.calcHist([frame_float], [1], None, [256], [0, 1]).flatten()
        hist_b = cv2.calcHist([frame_float], [0], None, [256], [0, 1]).flatten()

        self.hist_r, self.hist_g, self.hist_b = hist_r, hist_g, hist_b

        # Calculate statistics
        stats_text = []
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            stats = self.calculate_channel_stats(frame[:, :, i])
            stats_text.append(
                f"{color}: Mean={stats[0]:.1f} Med={stats[1]:.1f} Mode={stats[2]} "
                f"Min={stats[4]} Max={stats[5]} Std={stats[3]:.1f} Ent={stats[6]:.2f}"
            )

        img = self.plot_histogram_to_image(img)
        img = self.plot_stats_to_image(img, stats_list=stats_text)
        return img

    def plot_stats_to_image(self, np_img, stats_list=None, controls_list=None, text_color=(255, 255, 255)):
        """Improved text overlay with better formatting"""
        img_h, img_w = np_img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45  # Slightly smaller font
        thickness = 1
        line_type = cv2.LINE_AA
        line_height = 20
        margin = 10
        
        # Create overlay for transparency
        overlay = np_img.copy()
        
        # Draw statistics (left side)
        if stats_list:
            x_pos = margin
            y_start = img_h - 180
            
            for i, text in enumerate(stats_list):
                y_pos = y_start + i * line_height
                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                
                # Draw background
                cv2.rectangle(
                    overlay,
                    (x_pos - 5, y_pos - text_h - 5),
                    (x_pos + text_w + 5, y_pos + 5),
                    (0, 0, 0), -1
                )
                
                # Draw text
                cv2.putText(
                    overlay, text, 
                    (x_pos, y_pos), 
                    font, font_scale, 
                    text_color, thickness, line_type
                )

        # Draw controls (right side)
        if controls_list:
            x_pos = img_w - self.overlay_width + margin
            y_start = img_h - len(controls_list) * line_height - margin
            
            for i, text in enumerate(controls_list):
                y_pos = y_start + i * line_height
                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                x_pos_adjusted = img_w - text_w - margin
                
                # Draw background
                cv2.rectangle(
                    overlay,
                    (x_pos_adjusted - 5, y_pos - text_h - 5),
                    (x_pos_adjusted + text_w + 5, y_pos + 5),
                    (0, 0, 0), -1
                )
                
                # Draw text
                cv2.putText(
                    overlay, text,
                    (x_pos_adjusted, y_pos),
                    font, font_scale,
                    text_color, thickness, line_type
                )

        # Blend overlay with original image
        cv2.addWeighted(overlay, 0.7, np_img, 0.3, 0, np_img)
        return np_img

    def toggle(self):
        self.show_overlay = not self.show_overlay

    def apply_equalization(self, frame):
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def apply_filter(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = cv2.magnitude(sobelx, sobely)
        sobel = np.uint8(np.clip(sobel, 0, 255))
        return cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)

    def apply_linear_transform(self, frame, alpha=1.2, beta=20):
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)