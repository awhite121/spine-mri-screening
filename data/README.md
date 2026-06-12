# Data directory

This project was developed with private lumbar spine MRI DICOM files and labels. The data is not included in the public repository.

Expected structure for reproduction:

```text
data/
├── df_final.csv
├── train_label_coordinates.csv
└── train_images/
    └── <study_id>/<series_id>/<instance_number>.dcm
```

Do not commit medical images, protected health information, private labels, credentials, or cloud exports.
