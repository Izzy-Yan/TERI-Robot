"""Render a reproducible still using the face compositor and Pillow, not Pygame.

Pillow is needed only for this developer preview and for regenerating artwork.
The robot and interactive preview use Pygame and do not import Pillow.
"""
from pathlib import Path
import sys
import types
from PIL import Image, ImageChops, ImageOps


class Surface:
    def __init__(self, image):
        self.image = image.convert('RGBA')

    def copy(self): return Surface(self.image.copy())
    def get_size(self): return self.image.size
    def get_width(self): return self.image.width
    def get_height(self): return self.image.height

    def fill(self, color, special_flags=0):
        if len(color) == 3:
            color = (*color, 255)
        layer = Image.new('RGBA', self.image.size, color)
        if special_flags == 1:
            self.image = ImageChops.multiply(self.image, layer)
        elif special_flags == 2:
            rgb = ImageChops.add(self.image.convert('RGB'), layer.convert('RGB'))
            rgb.putalpha(self.image.getchannel('A'))
            self.image = rgb
        else:
            self.image = layer

    def blit(self, source, position, special_flags=0):
        x, y = position
        if special_flags:
            region = self.image.crop((x, y, x + source.image.width, y + source.image.height))
            self.image.paste(ImageChops.multiply(region, source.image), (x, y))
        else:
            self.image.alpha_composite(source.image, (x, y))


def load(path):
    with Image.open(path) as image:
        return Surface(image.copy())


def scale(source, size):
    return Surface(source.image.resize(size, Image.Resampling.LANCZOS))


def flip(source, horizontal, vertical):
    image = source.image
    if horizontal:
        image = ImageOps.mirror(image)
    if vertical:
        image = ImageOps.flip(image)
    return Surface(image)


def main():
    # This small adapter follows the same layer selection and positions as the
    # Pygame renderer. Antialiasing/compositing may differ slightly from SDL.
    fake = types.SimpleNamespace(
        image=types.SimpleNamespace(load=load),
        transform=types.SimpleNamespace(smoothscale=scale, flip=flip),
        Surface=lambda size, flags: Surface(Image.new('RGBA', size)),
        SRCALPHA=1, BLEND_RGBA_MULT=1, BLEND_RGB_ADD=2)
    sys.modules['pygame'] = fake
    from robot_face import draw_face

    class Still:
        def update(self, now): return ((0, 0), (0, 0), 1)
        def get_expression(self): return 'smirking'
        def get_activity(self): return None
        def get_brows(self): return (0, 0.48)
        def get_mouth_fade(self, now): return None

    output = Surface(Image.new('RGBA', (1000, 600)))
    draw_face(output, Still())
    output.image.convert('RGB').save(Path(__file__).with_name('face_preview.png'))


if __name__ == '__main__':
    main()
