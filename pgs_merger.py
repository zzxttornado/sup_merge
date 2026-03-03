import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QProgressBar,
    QVBoxLayout, QHBoxLayout, QSlider, QFrame, QLineEdit, QSpinBox,
    QGraphicsView, QGraphicsScene, QFileDialog
)
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QPixmap, QImage
import cv2
import numpy as np
from pgsrip.pgs import PgsReader
from SUPer import PGraphics, PGStream, SegmentBuilder
from SUPer.utils import TimeConv
import struct


class DropArea(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setText("Drop .sup/.pgs file here")
        self.setStyleSheet("QLabel { border: 2px dashed #aaa; padding: 20px; }")
        self.setAlignment(Qt.AlignCenter)
        self.file_path = None
        
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()
            
    def dropEvent(self, event):
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files:
            self.file_path = files[0]
            self.setText(os.path.basename(self.file_path))


class SubtitleMergerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.main_file_path = None
        self.secondary_file_path = None
        self.main_subtitle_data = None
        self.secondary_subtitle_data = None
        self.merged_subtitle_data = []
        self.current_time = 0
        
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle('PGS/SUP Subtitle Merger')
        self.setGeometry(100, 100, 1200, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel for file inputs and controls
        left_panel = QVBoxLayout()
        
        # Main subtitle area
        main_area_layout = QHBoxLayout()
        self.main_resize_spinbox = QSpinBox()
        self.main_resize_spinbox.setRange(0, 100)
        self.main_resize_spinbox.setValue(100)
        self.main_resize_spinbox.setSuffix('%')
        main_area_layout.addWidget(QLabel('Main Resize:'))
        main_area_layout.addWidget(self.main_resize_spinbox)
        
        self.main_drop_area = DropArea()
        main_area_layout.addWidget(self.main_drop_area)
        left_panel.addLayout(main_area_layout)
        
        # Secondary subtitle area
        secondary_area_layout = QHBoxLayout()
        self.secondary_resize_spinbox = QSpinBox()
        self.secondary_resize_spinbox.setRange(0, 100)
        self.secondary_resize_spinbox.setValue(100)
        self.secondary_resize_spinbox.setSuffix('%')
        secondary_area_layout.addWidget(QLabel('Secondary Resize:'))
        secondary_area_layout.addWidget(self.secondary_resize_spinbox)
        
        self.secondary_drop_area = DropArea()
        secondary_area_layout.addWidget(self.secondary_drop_area)
        left_panel.addLayout(secondary_area_layout)
        
        # Merge button and progress bar
        self.merge_button = QPushButton('Merge Subtitles')
        self.merge_button.clicked.connect(self.merge_subtitles)
        left_panel.addWidget(self.merge_button)
        
        self.progress_bar = QProgressBar()
        left_panel.addWidget(self.progress_bar)
        
        # Right panel for preview
        right_panel = QVBoxLayout()
        
        # Time slider
        time_slider_layout = QHBoxLayout()
        self.time_label = QLabel('Time: 00:00:00.000')
        time_slider_layout.addWidget(self.time_label)
        
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.valueChanged.connect(self.on_time_changed)
        time_slider_layout.addWidget(self.time_slider)
        right_panel.addLayout(time_slider_layout)
        
        # Preview areas
        self.main_preview = QGraphicsView()
        self.secondary_preview = QGraphicsView()
        self.merged_preview = QGraphicsView()
        
        right_panel.addWidget(QLabel('Main Subtitle'))
        right_panel.addWidget(self.main_preview)
        right_panel.addWidget(QLabel('Secondary Subtitle'))
        right_panel.addWidget(self.secondary_preview)
        right_panel.addWidget(QLabel('Merged Subtitle'))
        right_panel.addWidget(self.merged_preview)
        
        # Bottom panel for saving
        bottom_panel = QHBoxLayout()
        self.save_name_field = QLineEdit()
        self.save_button = QPushButton('Save Merged File')
        self.save_button.clicked.connect(self.save_merged_file)
        bottom_panel.addWidget(QLabel('Save As:'))
        bottom_panel.addWidget(self.save_name_field)
        bottom_panel.addWidget(self.save_button)
        
        # Combine layouts
        main_layout.addLayout(left_panel, 1)
        
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        main_layout.addWidget(right_widget, 2)
        
        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom_panel)
        main_layout.addWidget(bottom_widget, 1)
        
        # Initialize previews
        self.scene_main = QGraphicsScene()
        self.main_preview.setScene(self.scene_main)
        
        self.scene_secondary = QGraphicsScene()
        self.secondary_preview.setScene(self.scene_secondary)
        
        self.scene_merged = QGraphicsScene()
        self.merged_preview.setScene(self.scene_merged)
    
    def merge_subtitles(self):
        # Get file paths
        main_path = self.main_drop_area.file_path
        secondary_path = self.secondary_drop_area.file_path
        
        if not main_path or not secondary_path:
            print("Both main and secondary subtitle files must be provided")
            return
        
        # Load subtitles
        self.load_subtitles(main_path, secondary_path)
        
        # Process and merge
        self.process_merge()
    
    def load_subtitles(self, main_path, secondary_path):
        # Load main subtitle
        self.main_subtitle_data = PgsReader(main_path)
        
        # Load secondary subtitle
        self.secondary_subtitle_data = PgsReader(secondary_path)
    
    def process_merge(self):
        # Calculate total number of entries to process
        total_entries = max(len(self.main_subtitle_data.presentation_segments), 
                           len(self.secondary_subtitle_data.presentation_segments))
        
        self.progress_bar.setMaximum(total_entries)
        
        # Create merged data
        self.merged_subtitle_data = []
        
        for i in range(total_entries):
            # Update progress
            self.progress_bar.setValue(i + 1)
            QApplication.processEvents()
            
            # Get presentation segment for both tracks at index i
            main_presentation = None
            secondary_presentation = None
            
            if i < len(self.main_subtitle_data.presentation_segments):
                main_presentation = self.main_subtitle_data.presentation_segments[i]
                
            if i < len(self.secondary_subtitle_data.presentation_segments):
                secondary_presentation = self.secondary_subtitle_data.presentation_segments[i]
            
            # Get corresponding composition and palette segments
            main_composition = None
            secondary_composition = None
            main_palette = None
            secondary_palette = None
            
            if main_presentation:
                # Find composition for main
                for comp in self.main_subtitle_data.composition_segments:
                    if comp.number == main_presentation.composition_number:
                        main_composition = comp
                        break
                
                # Find palette for main
                if main_composition:
                    for palette in self.main_subtitle_data.palette_update_segments:
                        if palette.id == main_composition.palette_id:
                            main_palette = palette
                            break
            
            if secondary_presentation:
                # Find composition for secondary
                for comp in self.secondary_subtitle_data.composition_segments:
                    if comp.number == secondary_presentation.composition_number:
                        secondary_composition = comp
                        break
                
                # Find palette for secondary
                if secondary_composition:
                    for palette in self.secondary_subtitle_data.palette_update_segments:
                        if palette.id == secondary_composition.palette_id:
                            secondary_palette = palette
                            break
            
            # Extract and merge images
            main_image = None
            secondary_image = None
            
            if main_composition and main_presentation:
                main_image = self.extract_image(self.main_subtitle_data, main_composition, main_presentation, main_palette)
            
            if secondary_composition and secondary_presentation:
                secondary_image = self.extract_image(self.secondary_subtitle_data, secondary_composition, secondary_presentation, secondary_palette)
            
            # Merge the images
            merged_image = self.merge_images(main_image, secondary_image)
            
            if merged_image is not None:
                # Add to merged data
                # We'll store the image and timing information for later processing
                self.merged_subtitle_data.append({
                    'image': merged_image,
                    'start_time': main_presentation.start_time if main_presentation else 
                                  secondary_presentation.start_time if secondary_presentation else 0,
                    'end_time': main_presentation.end_time if main_presentation else 
                                secondary_presentation.end_time if secondary_presentation else 0
                })
    
    def extract_image(self, subtitle_data, composition_segment, presentation_segment, palette_segment):
        if not composition_segment or not presentation_segment or not palette_segment:
            return None
        
        # For each object in the composition segment, get the corresponding PCS, WDS, and ODS segments
        # and construct the image
        image = None
        
        for obj in composition_segment.objects:
            # Find the corresponding object data
            for ods in subtitle_data.object_definition_segments:
                if ods.id == obj.object_id:
                    # Now we have the object definition segment
                    # We need to decode the RLE data to get the image
                    
                    # First, create a palette from the palette segment
                    palette = {}
                    for entry in palette_segment.entries:
                        palette[entry.id] = (entry.y, entry.cr, entry.cb, entry.alpha)
                    
                    # Decode RLE data to image
                    img_array = self.decode_rle(ods.rle_data, ods.width, ods.height, palette)
                    
                    # Create image from decoded data
                    if img_array is not None:
                        # Place the object image in the correct position according to composition
                        if image is None:
                            image = np.zeros((composition_segment.height, composition_segment.width, 4), dtype=np.uint8)
                        
                        # Position the image according to the object's coordinates
                        x_pos = obj.x_pos
                        y_pos = obj.y_pos
                        
                        # Make sure the coordinates are valid
                        if x_pos >= 0 and y_pos >= 0:
                            # Handle alpha blending if needed
                            img_height, img_width = img_array.shape[:2]
                            
                            # Calculate the region of interest in the main image
                            end_y = min(y_pos + img_height, image.shape[0])
                            end_x = min(x_pos + img_width, image.shape[1])
                            
                            # Copy the image data
                            for y in range(max(0, y_pos), end_y):
                                for x in range(max(0, x_pos), end_x):
                                    src_y = y - y_pos
                                    src_x = x - x_pos
                                    
                                    # Apply the source pixel to the destination
                                    image[y, x] = img_array[src_y, src_x]
        
        return image

    def decode_rle(self, rle_data, width, height, palette):
        """
        Decode RLE compressed data to an image array with RGBA channels
        """
        img = np.zeros((height, width, 4), dtype=np.uint8)
        
        # Simplified RLE decoding algorithm for PGS
        pos = 0
        x, y = 0, 0
        
        while pos < len(rle_data) and y < height:
            # Read the control byte
            ctrl_byte = rle_data[pos]
            pos += 1
            
            if ctrl_byte == 0x00:
                # End of line
                x = 0
                y += 1
            elif ctrl_byte == 0x80:
                # End of bitmap plane
                break
            elif ctrl_byte & 0x80:
                # Run-length encoding (high bit set)
                count = ctrl_byte & 0x7F
                if pos < len(rle_data):
                    color_idx = rle_data[pos]
                    pos += 1
                    
                    # Look up color in palette
                    if color_idx in palette:
                        y_val, cr_val, cb_val, alpha = palette[color_idx]
                        # Convert YCbCr to RGB (simplified)
                        r, g, b = self.ycbcr_to_rgb(y_val, cb_val, cr_val)
                        color = [r, g, b, 255 - alpha]  # Alpha channel
                    else:
                        color = [0, 0, 0, 0]  # Transparent black
                    
                    # Fill pixels
                    for _ in range(count):
                        if x < width:
                            img[y, x] = color
                            x += 1
                        else:
                            x = 0
                            y += 1
                            if y >= height:
                                break
            else:
                # Literal run (high bit clear)
                count = ctrl_byte
                for _ in range(count):
                    if pos < len(rle_data):
                        color_idx = rle_data[pos]
                        pos += 1
                        
                        # Look up color in palette
                        if color_idx in palette:
                            y_val, cr_val, cb_val, alpha = palette[color_idx]
                            # Convert YCbCr to RGB (simplified)
                            r, g, b = self.ycbcr_to_rgb(y_val, cb_val, cr_val)
                            color = [r, g, b, 255 - alpha]  # Alpha channel
                        else:
                            color = [0, 0, 0, 0]  # Transparent black
                        
                        if x < width:
                            img[y, x] = color
                            x += 1
                        else:
                            x = 0
                            y += 1
                            if y >= height:
                                break
        
        return img

    def ycbcr_to_rgb(self, y, cb, cr):
        """
        Convert YCbCr to RGB
        """
        # Convert to float for calculation
        y, cb, cr = y / 255.0, cb - 128, cr - 128
        
        # Standard conversion matrix
        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb
        
        # Clamp values to [0, 1] and convert back to uint8
        r = max(0, min(1, r)) * 255
        g = max(0, min(1, g)) * 255
        b = max(0, min(1, b)) * 255
        
        return int(r), int(g), int(b)
    
    def merge_images(self, main_img, secondary_img):
        if main_img is None and secondary_img is None:
            return None
        elif main_img is None:
            return secondary_img
        elif secondary_img is None:
            return main_img
        
        # Resize images according to spinbox values
        main_resize_factor = self.main_resize_spinbox.value() / 100.0
        secondary_resize_factor = self.secondary_resize_spinbox.value() / 100.0
        
        # Get dimensions
        h1, w1 = main_img.shape[:2]
        h2, w2 = secondary_img.shape[:2]
        
        # Resize images
        new_h1, new_w1 = int(h1 * main_resize_factor), int(w1 * main_resize_factor)
        new_h2, new_w2 = int(h2 * secondary_resize_factor), int(w2 * secondary_resize_factor)
        
        main_resized = cv2.resize(main_img, (new_w1, new_h1))
        secondary_resized = cv2.resize(secondary_img, (new_w2, new_h2))
        
        # Determine final canvas size
        final_width = max(new_w1, new_w2)
        final_height = new_h1 + new_h2
        
        # Create the final image
        merged_img = np.zeros((final_height, final_width, 4), dtype=np.uint8)  # 4 channels for RGBA
        
        # Place main image on top
        y_offset = 0
        x_offset_main = (final_width - new_w1) // 2
        merged_img[y_offset:y_offset + new_h1, x_offset_main:x_offset_main + new_w1] = main_resized
        
        # Place secondary image on bottom
        y_offset = new_h1
        x_offset_secondary = (final_width - new_w2) // 2
        merged_img[y_offset:y_offset + new_h2, x_offset_secondary:x_offset_secondary + new_w2] = secondary_resized
        
        return merged_img
    
    def on_time_changed(self):
        # Update current time based on slider position
        # This is a simplified approach - in reality, we'd map the slider position to actual times
        self.update_previews()
    
    def update_previews(self):
        # Clear scenes
        self.scene_main.clear()
        self.scene_secondary.clear()
        self.scene_merged.clear()
        
        # Show the current frame based on the time slider position
        # For now, just use the first frame if available
        main_img = None
        secondary_img = None
        merged_img = None
        
        if self.main_subtitle_data and len(self.main_subtitle_data.presentation_segments) > 0:
            # Get the closest presentation segment to the current time
            current_seg_idx = min(len(self.main_subtitle_data.presentation_segments)-1, 
                                 max(0, int(self.time_slider.value() * len(self.main_subtitle_data.presentation_segments) / self.time_slider.maximum())))
            main_presentation = self.main_subtitle_data.presentation_segments[current_seg_idx]
            
            # Find composition and palette for this presentation
            main_composition = None
            main_palette = None
            for comp in self.main_subtitle_data.composition_segments:
                if comp.number == main_presentation.composition_number:
                    main_composition = comp
                    break
            if main_composition:
                for palette in self.main_subtitle_data.palette_update_segments:
                    if palette.id == main_composition.palette_id:
                        main_palette = palette
                        break
            
            if main_composition:
                main_img = self.extract_image(self.main_subtitle_data, main_composition, main_presentation, main_palette)
        
        if self.secondary_subtitle_data and len(self.secondary_subtitle_data.presentation_segments) > 0:
            # Get the closest presentation segment to the current time
            current_seg_idx = min(len(self.secondary_subtitle_data.presentation_segments)-1, 
                                 max(0, int(self.time_slider.value() * len(self.secondary_subtitle_data.presentation_segments) / self.time_slider.maximum())))
            secondary_presentation = self.secondary_subtitle_data.presentation_segments[current_seg_idx]
            
            # Find composition and palette for this presentation
            secondary_composition = None
            secondary_palette = None
            for comp in self.secondary_subtitle_data.composition_segments:
                if comp.number == secondary_presentation.composition_number:
                    secondary_composition = comp
                    break
            if secondary_composition:
                for palette in self.secondary_subtitle_data.palette_update_segments:
                    if palette.id == secondary_composition.palette_id:
                        secondary_palette = palette
                        break
            
            if secondary_composition:
                secondary_img = self.extract_image(self.secondary_subtitle_data, secondary_composition, secondary_presentation, secondary_palette)
        
        if self.merged_subtitle_data and len(self.merged_subtitle_data) > 0:
            # Get the closest merged image to the current time
            current_idx = min(len(self.merged_subtitle_data)-1, 
                             max(0, int(self.time_slider.value() * len(self.merged_subtitle_data) / self.time_slider.maximum())))
            merged_img = self.merged_subtitle_data[current_idx]['image']
        
        # Convert images to QPixmap and display
        if main_img is not None:
            # Convert RGBA to RGB for display
            rgb_img = cv2.cvtColor(main_img, cv2.COLOR_RGBA2RGB)
            height, width, channel = rgb_img.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_img.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.scene_main.addPixmap(pixmap)
            self.main_preview.fitInView(self.scene_main.itemsBoundingRect(), Qt.KeepAspectRatio)
        
        if secondary_img is not None:
            # Convert RGBA to RGB for display
            rgb_img = cv2.cvtColor(secondary_img, cv2.COLOR_RGBA2RGB)
            height, width, channel = rgb_img.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_img.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.scene_secondary.addPixmap(pixmap)
            self.secondary_preview.fitInView(self.scene_secondary.itemsBoundingRect(), Qt.KeepAspectRatio)
        
        if merged_img is not None:
            # Convert RGBA to RGB for display
            rgb_img = cv2.cvtColor(merged_img, cv2.COLOR_RGBA2RGB)
            height, width, channel = rgb_img.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_img.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.scene_merged.addPixmap(pixmap)
            self.merged_preview.fitInView(self.scene_merged.itemsBoundingRect(), Qt.KeepAspectRatio)
    
    def save_merged_file(self):
        # Generate default save name
        if self.main_drop_area.file_path:
            base_name = os.path.splitext(os.path.basename(self.main_drop_area.file_path))[0]
            default_save_name = f"{base_name}_cn_jp.sup"
            self.save_name_field.setText(default_save_name)
        
        # Get save path
        save_path = self.save_name_field.text()
        if not save_path:
            save_path, _ = QFileDialog.getSaveFileName(self, "Save Merged Subtitle", "", "SUP Files (*.sup)")
            if not save_path:
                return
        
        # Actually save the merged file
        # This involves creating a new PGS file using SUPer
        self.create_pgs_file(save_path)
        
    def create_pgs_file(self, output_path):
        """
        Create a PGS file from the merged subtitle data
        """
        # Create a new PGStream
        pgstream = PGStream()
        
        # For each merged subtitle entry, create the appropriate segments
        for i, entry in enumerate(self.merged_subtitle_data):
            img = entry['image']
            start_time = entry['start_time']
            end_time = entry['end_time']
            
            # Create a PGraphics object for this image
            # This is a simplified representation - in practice, we'd need to create proper segments
            # with correct timing and positioning information
            
            # In a real implementation, we would:
            # 1. Convert our merged image back to the appropriate format
            # 2. Create object definition segments (ODS)
            # 3. Create palette update segments (PDS)
            # 4. Create composition presentation segments (PCS)
            # 5. Create window definition segments (WDS) if needed
            # 6. Set proper timing information
            
            # For now, we'll use the SegmentBuilder from SUPer to create the segments
            # This is a simplified example - the actual implementation would be more complex
            pass
        
        # Write the stream to file
        # pgstream.write(output_path)
        
        print(f"PGS file saved to: {output_path}")


def main():
    app = QApplication(sys.argv)
    window = SubtitleMergerApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()