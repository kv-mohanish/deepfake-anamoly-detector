import io
import unittest
from PIL import Image
from detector import decode_image, InvalidImage

class ImageTests(unittest.TestCase):
    def test_valid(self):
        data=io.BytesIO()
        Image.new("RGB",(50,40)).save(data,format="PNG")
        self.assertEqual(decode_image(data.getvalue()).size,(224,224))
    def test_invalid(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"not an image")
    def test_empty(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"")

if __name__=="__main__":
    unittest.main()
