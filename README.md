# Pencil Sketch Generator

A project for my Digital Image Processing course. The program takes a photo and turns it into an image that looks like it was drawn by hand with a pencil: dark outlines, shading made of strokes that follow the shapes in the picture, and a bit of paper grain.

All of the image processing is written by me with NumPy and SciPy. Pillow is only used to read, save and resize image files.

![Pencil sketch of the church of St. John at Kaneo in Ohrid](examples/sketches/ohrid_church_sketch.jpg)

## Examples

| Photo | Pencil sketch | Colored pencil |
| --- | --- | --- |
| ![Church of St. John at Kaneo, Ohrid](examples/photos/ohrid_church.jpg) | ![Pencil sketch of the church](examples/sketches/ohrid_church_sketch.jpg) | ![Colored pencil version of the church](examples/sketches/ohrid_church_color.jpg) |
| ![Tabby cat](examples/photos/cat.jpg) | ![Pencil sketch of the cat](examples/sketches/cat_sketch.jpg) | ![Colored pencil version of the cat](examples/sketches/cat_color.jpg) |
| ![Street with steps in the old town of Ohrid](examples/photos/ohrid_street.jpg) | ![Pencil sketch of the street](examples/sketches/ohrid_street_sketch.jpg) | ![Colored pencil version of the street](examples/sketches/ohrid_street_color.jpg) |
| ![Bicycle in front of a yellow wall](examples/photos/bicycle.jpg) | ![Pencil sketch of the bicycle](examples/sketches/bicycle_sketch.jpg) | ![Colored pencil version of the bicycle](examples/sketches/bicycle_color.jpg) |

Every step for the cat photo (the single images come from `python sketch.py examples/photos/cat.jpg --steps`, here put together in one picture):

![All steps of the pipeline for the cat photo](examples/steps.jpg)

The example photos are from Unsplash and free to use under the Unsplash License. Photos by Adventure Albania (church), Lloyd Henneman (cat), Bushra Shabani (street) and Chris Barbalis (bicycle).

## How it works

1. **Grayscale.** The photo is turned into luminance with the Rec. 601 weights (0.299 R + 0.587 G + 0.114 B).
2. **Guided filter.** Edge preserving smoothing (He, Sun and Tang). In every window the output is a linear function of the image, so flat areas get averaged and strong edges stay sharp. It removes noise and small texture that would otherwise turn into random lines. The box filter inside it uses an integral image, so a window mean costs 4 lookups no matter how big the window is.
3. **Structure tensor.** The products of the gradients are smoothed and the 2x2 tensor is solved for its eigenvalues in closed form. This gives the direction of the edges at every pixel and a coherence value that says how strongly oriented the area is.
4. **Flow based XDoG outlines.** A difference of Gaussians is taken across the edges (along the gradient), then smoothed along the edges by walking along the direction field (line integral convolution). A soft tanh threshold turns the result into lines with natural pencil darkness.
5. **Histogram matching.** Photos can be dark or bright, but a pencil drawing is mostly light paper. I match the histogram to a target where the number of pixels grows exponentially towards white, p(v) ~ exp(k v).
6. **Strokes along the field.** Start points are placed with a probability that follows the darkness, then every point is traced forward and backward along the direction field and leaves a stroke that fades at both ends. Darker areas get a second and a third layer at an angle (cross hatching). In flat areas the strokes fall back to a diagonal direction, the way a hand would hatch.
7. **Paper texture.** Noise with a 1/f^beta spectrum made with the FFT gives the paper grain, and the graphite sticks more to the bumps of the paper.
8. **Putting it together.** The layers are multiplied like graphite building up on paper. A soft fill layer adds the tone that the strokes did not reach. There is also a colored pencil mode that works in Lab color space (the sRGB to Lab conversion is written by hand too).

## Installation

I used Python 3.12.

```
git clone https://github.com/teodoravel/pencil-sketch-generator.git
cd pencil-sketch-generator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS the activate line is `source .venv/bin/activate`.

## Usage

### Window app

```
python app.py
```

Open a photo, move the sliders if you want, press **Make sketch** and then **Save sketch**. Ctrl+O opens an image and Ctrl+S saves the result. The work runs in a second thread, so the window stays responsive and shows the progress.

### Command line

```
python sketch.py photo.jpg
python sketch.py photo.jpg -o drawing.png --color
python sketch.py my_photos/ -o results/ --steps
```

The results go to the `results` folder by default. With `--steps` the image after every step is saved too.

| Option | What it does |
| --- | --- |
| `--size` | longer side of the result in pixels (default 1200) |
| `--lines` | darkness of the outlines, 0 to 1 |
| `--line-width` | thickness of the outlines, 1 is normal |
| `--shading` | amount of strokes, 0 to 2 |
| `--length` | stroke length, 1 is normal |
| `--color` | colored pencil instead of graphite |
| `--no-paper` | plain white paper |
| `--seed` | random seed, the same seed gives the same strokes |

## Project structure

```
app.py              window app (Tkinter)
sketch.py           command line tool
pencil/
    utils.py        loading, saving, resizing, grayscale
    filters.py      Gaussian blur, integral image, box filter, guided filter
    orientation.py  structure tensor and direction field
    flow.py         bilinear sampling and walking along the field
    lines.py        flow based XDoG outlines
    tonemap.py      histogram matching
    hatching.py     pencil strokes and cross hatching
    paper.py        paper texture with the FFT
    color.py        sRGB and Lab conversion
    pipeline.py     all the steps together
tests/              tests for the algorithms
examples/           example photos and the sketches made from them
```

## Tests

The tests check the algorithms on small synthetic images, for example that the integral image box filter gives the same result as a slow loop, that the structure tensor finds the right angle of stripes, and that histogram matching really gives the target distribution.

```
python -m pytest
```

## References

- K. He, J. Sun, X. Tang. Guided Image Filtering. ECCV 2010 and IEEE TPAMI 2013.
- F. C. Crow. Summed-Area Tables for Texture Mapping. SIGGRAPH 1984.
- J. Bigun, G. H. Granlund. Optimal Orientation Detection of Linear Symmetry. ICCV 1987.
- H. Kang, S. Lee, C. K. Chui. Coherent Line Drawing. NPAR 2007.
- H. Winnemöller, J. E. Kyprianidis, S. C. Olsen. XDoG: An eXtended Difference-of-Gaussians Compendium Including Advanced Image Stylization. Computers and Graphics, 2012.
- B. Cabral, L. Leedom. Imaging Vector Fields Using Line Integral Convolution. SIGGRAPH 1993.
- X. Mao, Y. Nagasaka, A. Imamiya. Automatic Generation of Pencil Drawing from 2D Images Using Line Integral Convolution. CAD/Graphics 2001.
- R. C. Gonzalez, R. E. Woods. Digital Image Processing (histogram specification).
- Z. Tong, X. Chen, B. Ni, X. Wang. Sketch Generation with Drawing Process Guided by Vector Flow and Grayscale. AAAI 2021. The idea of strokes that follow a direction field and get darker with the gray level comes from this paper. My implementation uses different methods for every step.
