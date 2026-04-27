from easydict import EasyDict as edict

# make training faster
# our RAM is 256G
# mount -t tmpfs -o size=140G  tmpfs /train_tmp


config = edict()
config.margin_list = (1.0, 0.0, 0.4)
config.network = "edgeface_xs_gamma_06"
config.resume = False
config.output = 'edgeface_xs_gamma_06/'
config.embedding_size = 512
config.sample_rate = 1
config.fp16 = False
config.weight_decay = 0.05
config.batch_size = 512
config.optimizer = "adamw"
config.lr = 3e-3
config.verbose = 2000
config.dali = True
config.dali_aug = True  # true for training and false for test

config.num_workers = 6

config.rec = "data/sa_data_train" #custom_train for training and custom_test for testing
config.num_classes = 494   #494 for train and 496 for test
config.num_image = 49220  #2503 for test and 2461 for train for 49220 augmented train  and 49260 for augmented test
config.num_epoch =1
config.warmup_epoch = 2
config.val_targets = []

