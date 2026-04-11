import sys
try:
    from PIL import Image
    import pytesseract
    print("test_1:", pytesseract.image_to_string(Image.open('test_1.jpg')).strip())
    print("test_2:", pytesseract.image_to_string(Image.open('test_2.jpg')).strip())
except Exception as e:
    print(e)
