# WaveDetectorInator3000
by Tucker Corwen and Henry Watson

Estimating surf size from Sentinel-2 satellite images, as a first step towards finding new surf spots.

The original 2023 project (kept [below](#original-project-2023)) reached 48% accuracy on 23 hand-labelled Biarritz images, which was the same as always guessing 2–4 ft. The current pipeline downloads images straight from Google Earth Engine, labels them automatically from historical wave-model data, and evaluates on beaches the model has never seen.

## Results

On **four beaches never used for training or for any design decision** (Lacanau, Zarautz, Guincho, Ocean Beach; 1,261 images), a model trained on ten other spots gets:

| Model | Exact class | Balanced accuracy | Within ±1 class | Height error | Correlation |
|---|---|---|---|---|---|
| Always guess the most common class | 30% | 20% | 68% | 0.58 m | — |
| **Whitewater fraction** | 38% | **53%** | 87% | **0.36 m** | **0.84** |
| ResNet-50 features | 42% | 36% | 87% | 0.62 m | 0.68 |
| ResNet-50 + whitewater | 45% | 39% | **90%** | 0.50 m | 0.79 |

Size classes are 0–2, 2–4, 4–6, 6–8 and 8+ ft of modelled significant wave height. "Height error" is mean absolute error in metres.

![Predicted vs modelled wave height on the four unseen beaches](results_test/hs_scatter_unseen.png)

What this shows:

- **Breaking-wave foam carries most of the signal.** The fraction of bright whitewater pixels over the sea transfers to new beaches. ResNet-50 features mostly learn what each training beach looks like, so they do well on known beaches but worse on new ones.
- **On beaches it has trained on, ResNet-50 is best.** Holding out one year at a time across the ten training spots, ResNet-50 + whitewater reaches 0.84 correlation, 0.32 m error and 95% within ±1 class.
- **Days under about 1 m can't be told apart.** At 10 m per pixel there is no visible foam, so every small day gets a similar prediction.
- **Sheltered breaks need better labels.** Labels are offshore wave height. At Huntington (behind the Channel Islands), Anchor Point and Supertubos the swell that reaches the break is different, and the images and labels disagree.
- **Per-beach calibration helps a little.** Fitting a linear correction on 10 labelled days at a new beach raises within ±1 class to 93–98%, but lowers balanced accuracy, because rare flat and huge days get pulled towards average.
- **Swell-line spacing gives a rough period, but doesn't improve height.** Measuring the spacing of swell lines offshore (from the colour images, or from raw near-infrared, where swell is much clearer) predicts swell period only a little better than the date alone, and adding it leaves height predictions about where whitewater alone puts them. On the unseen beaches, whitewater + infrared swell scores 88% within ±1 class and 0.85 correlation, against whitewater's 87% and 0.84. Neither version fixes the slight overestimate on 12–15 s days.

## How it works

1. **[`gee_download.py`](gee_download.py)** finds Sentinel-2 surface-reflectance images of each spot in [`spots.json`](spots.json). It measures cloud only in a 6 km box around the spot, using Sentinel-2's own scene classification, instead of requiring a cloud-free 100 km scene. Biarritz goes from 45 usable images to 212. It downloads a 3 km × 3 km true-colour PNG per date (306 × 306 px at 10 m) and skips blank frames.
2. **[`label_waves.py`](label_waves.py)** labels each image with modelled wave height, period and direction at the satellite pass time (about 11:00 UTC), from the free [Open-Meteo marine archive](https://open-meteo.com/en/docs/marine-weather-api). It uses Météo-France's wave model from October 2021 and ERA5 before that, with ERA5 scaled per spot to match Météo-France where they overlap.
3. **[`train.py`](train.py)** builds three kinds of features: the whitewater fraction over each spot's automatically detected sea area; swell-line spacing from a 2D Fourier transform of offshore sea tiles, both from the colour images and from raw 16-bit near-infrared over a 6 km box (`gee_download.py --nir`); and frozen ImageNet ResNet-50 features. It trains logistic regression (size class) and ridge regression (height, and period as a check), and evaluates with leave-one-year-out and leave-one-beach-out cross-validation.
4. **[`test_unseen.py`](test_unseen.py)** trains once on all spots in `data/` and scores the held-out beaches in `data_test/` (listed in [`test_spots.json`](test_spots.json)).

Results and plots are written to [`results/`](results) and [`results_test/`](results_test). Label indexes (`data*/<spot>/index.csv`) are committed; the images are not, since `gee_download.py` re-creates them.

## Running it

You need a Google account with an [Earth Engine Cloud project](https://code.earthengine.google.com/register) (free for noncommercial use). Set your project ID in `PROJECT` at the top of `gee_download.py`.

```bash
python3 -m venv ~/.venvs/gee
~/.venvs/gee/bin/pip install earthengine-api requests torch torchvision scikit-learn scipy pillow matplotlib
~/.venvs/gee/bin/earthengine authenticate
```

Then, from the repo folder:

```bash
~/.venvs/gee/bin/python gee_download.py                 # images for spots.json  -> data/
~/.venvs/gee/bin/python label_waves.py                  # wave labels            -> data/*/index.csv
~/.venvs/gee/bin/python gee_download.py --nir           # raw infrared, 6 km box -> data/*/*_nir.npz
~/.venvs/gee/bin/python train.py                        # cross-validation       -> results/
~/.venvs/gee/bin/python gee_download.py --spots test_spots.json --out data_test
~/.venvs/gee/bin/python label_waves.py --spots test_spots.json --data data_test
~/.venvs/gee/bin/python gee_download.py --nir --spots test_spots.json --out data_test
~/.venvs/gee/bin/python test_unseen.py                  # unseen-beach test      -> results_test/
```

To add a spot, add its centre point and an offshore `wave_point` to `spots.json`. Downloading all ten spots (3,740 images, about 800 MB) takes a few minutes; re-running skips images already on disk and keeps any labels typed into `wave_height_ft`. The infrared download is larger (about 2.5 GB for the ten spots). If you skip it, the infrared features are set to zero and the other models still run.

## Original project (2023)

Wave Classifier with Satellite Images
Welcome to the Wave Classifier repository! This project leverages state-of-the-art deep learning techniques to classify ocean waves using satellite images. Understanding and categorizing wave patterns in satellite imagery is a first step to being able to find new surf spots around the world.  

Overview:
Satellite imagery provides a unique perspective on Earth's oceans, offering a wealth of information about wave dynamics. This project employs a powerful convolutional neural network, specifically the InceptionV3 architecture for feature collection. We then trained a Logistic Regression on the feature collection from InceptionV3. In the end, our model was unsuccessful at accurately classifying images.

<img width="504" alt="Screen Shot 2023-12-05 at 1 43 33 AM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/a1b372d3-2b75-4894-b8a6-3e07fe430623">
Above is our test results boasting a measly 48% accuracy


Dataset:
To collect data we used the Google Earth Engine, a pruduct of goolge that allows for cloud computed exploration of the vast collection of satellite imagery. In specific we chose to use sentinel2 images because they gave us a high resolution of 10 meter pixels at a fairly high frequency of one image every 5-10 days. There were two main chalenges we encountered during data collection, cloud coverage and labeling.
Sadly, coastlines are often some of the cloudiest places in the world which made it hard for us to collect a large enough dataset from individual surf spots. Filtering out all images with more than 0% cloud coverage left us with a pretty small dataset. 5 years of satellite images of Biarritz, a popular surf spot in France yielded just 45 cloudless images. 

Below is a code snippet of what we used to harvest cloudless image collections from Sentinel2 of our desired beaches.

<img width="479" alt="Screen Shot 2023-12-05 at 3 29 01 PM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/87e3cedb-9737-4f1b-98c1-cf87e96ead47">

Below is the visual parameter we used to isolate B2, B3, B4

<img width="456" alt="Screen Shot 2023-12-05 at 3 31 12 PM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/bf7561bc-d8a8-4821-9ced-ab321ed46435">

Image labeling was done all by hand which proved to be a very time consuming and tedious job. This fourther limited the size of our dataset given the time constraintes of our project. We used surfline archives search the wave heights at ddesired days based on their bouy measurments. Below is a snippet of Biarritz on December 19, 2021.

<img width="400" alt="Screen Shot 2023-12-05 at 3 39 07 PM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/4821d41e-3440-4a0f-86f4-4fa34ff2c37d">

below is the sentinel image from the same day labeled as 2-4 in our dataset.

<img width="401" alt="Screen Shot 2023-12-05 at 1 24 57 AM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/d545251a-c636-437a-bfc3-4287b2074c11">



Due to to the limited size of our Dataset the distribution of wave size made for an unfavorable training set. 
<img width="400" alt="Screen Shot 2023-12-05 at 1 36 14 AM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/e32f5ed9-be2d-4b01-a615-b2bec9cde2c2">

This resulted in our model overfitting to the 2-4 feet result as seen in our confusion matrix below.
![confusion_matrix (1)](https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/97f03ce9-3a34-466e-9e61-6adec2586393)


Image Preprocessing: Prior to model training, satellite images undergo meticulous preprocessing, including resizing, normalization, and data augmentation. Fourthermore we flip each image inorder to double the size our dataset.
<img width="700" alt="Screen Shot 2023-12-05 at 11 00 33 AM" src="https://github.com/HenryWatson11/WaveDetectorInator3000/assets/152929762/3742fbd0-ca97-4560-9b1a-31ee6b96a3cf">

Key Takeaways:
Throughout this project Tucker and I never really felt comfortable with where we were at. Using Google Earth Engine proved to be difficult from the start as it's a platform neither of us had ever used before. Furthermore we were both new to java script as well as how images were stored. It took us a long time to finally get a collection of images downloaded and we still needed to label them by hand. All in all, data collection was quite the eye opening experience as to why deep learning models can be so challenging to train. After all, our model failed to beat fifty percent accuracy due to a shortage of data. 
In the code attatched you will se many of our unused snippets.




