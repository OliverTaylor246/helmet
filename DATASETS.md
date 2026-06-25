# Helmet Dataset Options

## Already on this Mac

The best immediate starting point is already installed here:

```text
/Users/smile/helmet/datasets/SFCHD -> /Users/smile/WendyOS/hat/datasets/SFCHD
```

It is already converted to YOLO format:

```text
/Users/smile/helmet/datasets/SFCHD/data.yaml
```

Current class map:

```text
0 person
1 helmet
2 self_clothes
3 safety_clothes
4 head
5 blur_head
6 blur_clothes
```

That is useful because reliable "no helmet" detection should look for a person
and an exposed head, not only the presence of a helmet somewhere in the frame.

## Best Public Datasets to Snag

1. SFCHD-SCALE
   - Good first choice for this camera project.
   - Industrial safety clothing and helmet dataset.
   - Includes `person`, `helmet`, and `head`.
   - Local copy is already installed under `WendyOS/hat`.
   - Source: https://github.com/lijfrank-open/SFCHD-SCALE

2. SHWD, Safety Helmet Wearing Dataset
   - Good helmet/head dataset for hard-hat detection.
   - Includes helmet-wearing positives and normal head negatives.
   - Source: https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset

3. SH17
   - Broader PPE dataset for industrial scenes.
   - Useful if this grows beyond helmets into vest, mask, gloves, etc.
   - Source: https://github.com/ahmadmughees/SH17dataset

4. SHEL5K
   - Extended safety helmet dataset with richer labels than the older Kaggle hard-hat set.
   - Useful for comparing no-helmet cases.
   - Source: https://data.mendeley.com/datasets/9rcv8mm682/4

## Recommendation

Use SFCHD first because it is already downloaded and has the right classes.
Then collect 100-300 stills from this exact Marquis camera angle and fine-tune.
Public datasets give a baseline, but the deployed camera's height, lens, lighting,
and background will dominate real-world quality.

For a production rule, use this logic:

```text
detect person
detect helmet/head
associate helmet/head with upper part of each person
report:
  helmet_on
  helmet_missing
  unknown
```
