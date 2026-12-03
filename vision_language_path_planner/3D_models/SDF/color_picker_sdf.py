import sys
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, 
                             QVBoxLayout, QColorDialog, QTextEdit, QLabel)
from PyQt5.QtGui import QColor
from PyQt5.QtCore import Qt  # <-- Added this import

class SDFColorPicker(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle('Gazebo SDF Material Generator')
        self.resize(400, 300)
        
        # Main layout
        layout = QVBoxLayout()

        # Instruction label
        self.label = QLabel("Click the button to open the color picker.\nUse the eyedropper icon to pick from your screen.")
        layout.addWidget(self.label)

        # Pick Color Button
        self.btn = QPushButton('Open Color Picker', self)
        self.btn.clicked.connect(self.showColorDialog)
        layout.addWidget(self.btn)

        # Text box to display generated SDF
        self.textEdit = QTextEdit(self)
        self.textEdit.setReadOnly(True)
        self.textEdit.setPlaceholderText("Generated <material> SDF will appear here...")
        layout.addWidget(self.textEdit)

        self.setLayout(layout)

    def showColorDialog(self):
        # In PyQt5, the flag is QColorDialog.ShowAlphaChannel
        color = QColorDialog.getColor(options=QColorDialog.ShowAlphaChannel)

        if color.isValid():
            self.generateSDF(color)

    def generateSDF(self, color):
        r = color.redF()
        g = color.greenF()
        b = color.blueF()
        a = color.alphaF()

        sdf_snippet = (
            "        <material>\n"
            f"          <ambient>{r:.4f} {g:.4f} {b:.4f} {a:.4f}</ambient>\n"
            f"          <diffuse>{r:.4f} {g:.4f} {b:.4f} {a:.4f}</diffuse>\n"
            "          <specular>0.1000 0.1000 0.1000 1.0000</specular>\n"
            "        </material>"
        )
        
        # Display in the text box
        self.textEdit.setText(sdf_snippet)

        # Copy to clipboard
        clipboard = QApplication.clipboard()
        clipboard.setText(sdf_snippet)

        # Update the label to give user feedback
        self.label.setText("✅ SDF Copied to clipboard!\nClick the button to pick another color.")

if __name__ == '__main__':
    # --- NEW: Enable High DPI scaling for PyQt5 ---
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    window = SDFColorPicker()
    window.show()
    
    sys.exit(app.exec_())
