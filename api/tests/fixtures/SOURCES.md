# Test fixtures

Small (max 256 px, JPEG q88) face images for smoke tests and a rough
accuracy check of the model. Not a benchmark: n=20, see docs/BUILDOUT.md.

## real/ (10 images)
Official U.S. government portraits from Wikimedia Commons
(`https://commons.wikimedia.org/wiki/File:<name>`), public domain as works of
the U.S. federal government. Downloaded 2026-12-23, downscaled and renamed
(lowercase, underscores).

- Official_Portrait_of_President_Reagan_1981.jpg
- President_Barack_Obama.jpg
- Official_portrait_of_Barack_Obama.jpg
- Joe_Biden_presidential_portrait.jpg
- Kamala_Harris_Vice_Presidential_Portrait.jpg
- Mike_Pence_official_Vice_Presidential_portrait.jpg
- JimmyCarterPortrait2.jpg
- George-W-Bush.jpeg
- Bill_Clinton.jpg
- Donald_Trump_official_portrait.jpg

## ai/ (10 images)
StyleGAN-generated faces from https://thispersondoesnotexist.com/random-person.jpeg
(1024x1024 originals, downloaded 2026-12-23, downscaled). Synthetic people; no
real subject.
