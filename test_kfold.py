from medpy import metric
from scipy.ndimage import zoom
import torchvision.transforms
import torch.optim
from Load_Dataset import ValGenerator, ImageToImage2D_kfold
from torch.utils.data import DataLoader
import warnings
import time
warnings.filterwarnings("ignore")
import Config as config
import matplotlib.pyplot as plt
from tqdm import tqdm

from nets.UDTransNet import UDTransNet
from nets.TF_configs import get_model_config

import os
from utils import *
import cv2



def show_ens(predict_save,input_img, labs, save_path):
    fig, ax = plt.subplots()
    plt.imshow(predict_save, cmap='gray')
    plt.axis("off")
    height, width = predict_save.shape
    fig.set_size_inches(width / 100.0 / 3.0, height / 100.0 / 3.0)
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(save_path, dpi=300)
    plt.close()

def calculate_metric_percase(pred_mask, true_mask):
    # Binarize masks 
    pred_bin = (pred_mask > 0).astype(np.uint8)
    true_bin = (true_mask > 0).astype(np.uint8)

    #  Compute metrics 
    if pred_bin.sum() > 0 and true_bin.sum() > 0:
        dice_val = metric.binary.dc(pred_bin, true_bin)
        iou_val  = metric.binary.jc(pred_bin, true_bin)
        return dice_val, iou_val
    elif pred_bin.sum() == 0 and true_bin.sum() == 0:
        # Perfect match: both empty masks
        return 1.0, 1.0
    else:
        # One mask is empty, the other is not
        return 0.0, 0.0

def show_image_with_dice(pred_mask, true_mask, save_path):


    pred_mask_f = pred_mask.astype(np.float32)
    true_mask_f = true_mask.astype(np.float32)

    
    # Binary segmentation 
    dice = (2 * np.sum(pred_mask_f * true_mask_f)) / (np.sum(pred_mask_f) + np.sum(true_mask_f) + 1e-5)
    iou  = jaccard_score(true_mask_f.reshape(-1), pred_mask_f.reshape(-1))
    return dice, iou
    

def vis_and_save_heatmap(ensemble_models, input_img, img_RGB, labs,lab_img, vis_save_path):
    outputs = []
    dice_pred, iou_pred = [],[]
    for model_ in ensemble_models:
        output = model_(input_img.cuda())
        pred_class = torch.where(output>0.5,torch.ones_like(output),torch.zeros_like(output))
        predict_save = pred_class[0].cpu().data.numpy()
        outputs.append(predict_save)
        dice_pred_tmp, iou_tmp = show_image_with_dice(predict_save, labs, save_path=vis_save_path+'_predict'+model_type+'.jpg')
        dice_pred.append(dice_pred_tmp)
        iou_pred.append(iou_tmp)

    predict_save = np.array(outputs).mean(0)
    predict_save = np.reshape(predict_save, (config.img_size, config.img_size))
    predict_save = np.where(predict_save>0.5,1,0)
    show_ens(predict_save, img_RGB, lab_img, save_path=vis_save_path+'_pred5f_'+model_type+'.jpg')
    return dice_pred, iou_pred




if __name__ == '__main__':
    ## PARAMS
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    ensemble_models=[]
    test_session = config.test_session

    for i in range(0,5):
        
        test_num = 80
        model_type = config.model_name
        model_path = "./GlaS_kfold/"+model_type+"/"+test_session+"/models/fold_"+str(i+1)+"/best_model-"+model_type+".pth.tar"

        
        save_path    = config.task_name +'/'+ model_type +'/' + test_session + '/'

        att_vis_path = "./" + config.task_name + '_visualize_test/'

        if not os.path.exists(att_vis_path):
            os.makedirs(att_vis_path)

        maxi = 5
        if not os.path.exists(model_path):
            maxi = i
            print("====",maxi, "models loaded ====")
            break
        checkpoint = torch.load(model_path, map_location='cuda')

        
        if model_type == 'UDTransNet':
            config_vit = get_model_config()
            model = UDTransNet(config_vit, 
                   in_channels=config.n_channels, 
                   num_classes=config.n_labels, 
                   image_size=config.img_size)

        else: raise TypeError('Please enter a valid name for the model type')

        model = model.cuda()
        if torch.cuda.device_count() > 1:
            print ("Let's use {0} GPUs!".format(torch.cuda.device_count()))
            model = nn.DataParallel(model, device_ids=[0,1,2,3])

        model.load_state_dict(checkpoint['state_dict'])
        print('Model loaded !')
        model.eval()
        ensemble_models.append(model)

    
    filelists = os.listdir(config.test_dataset+"/img")
    
    tf_test = ValGenerator(output_size=[config.img_size, config.img_size])
    test_dataset = ImageToImage2D_kfold(config.test_dataset,
                                        tf_test,
                                        image_size=config.img_size,
                                        task_name=config.task_name,
                                        filelists=filelists,
                                        split='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)


    dice_pred = np.zeros((maxi))
    iou_pred = np.zeros((maxi))
    dice_class = np.zeros((maxi,8))
    dice_ens = 0.0
    dice_5folds = []
    iou_5folds = []
    end = time.time()
    with tqdm(total=test_num, desc='Test visualize', unit='img', ncols=70, leave=True) as pbar:
        for i, (sampled_batch, names) in enumerate(test_loader, 1):
            test_data, test_label = sampled_batch['image'], sampled_batch['label']

            if config.n_labels ==1:
                arr=test_data.numpy()
                arr = arr.astype(np.float32())
                lab=test_label.data.numpy()
                img_lab = np.reshape(lab, (lab.shape[1], lab.shape[2])) * 255

                fig, ax = plt.subplots()
                plt.imshow(img_lab, cmap='gray')
                plt.axis("off")
                height, width = config.img_size, config.img_size
                fig.set_size_inches(width / 100.0 / 3.0, height / 100.0 / 3.0)
                plt.gca().xaxis.set_major_locator(plt.NullLocator())
                plt.gca().yaxis.set_major_locator(plt.NullLocator())
                plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
                plt.margins(0, 0)
                plt.savefig(att_vis_path+str(i)+"_lab.jpg", dpi=300)
                plt.close()

                img_RGB = cv2.imread(config.test_dataset+"img/"+names[0],1)
                img_RGB = cv2.resize(img_RGB,(config.img_size,config.img_size))


                lab_img = cv2.imread(config.test_dataset+"labelcol/"+names[0][:-4]+".png",0)
                lab_img = cv2.resize(lab_img,(config.img_size,config.img_size))
                input_img = torch.from_numpy(arr)

                dice_pred_t,iou_pred_t = vis_and_save_heatmap(ensemble_models, input_img, img_RGB, lab, lab_img, att_vis_path+str(i))

            

            dice_pred_t = np.array(dice_pred_t)
            iou_pred_t = np.array(iou_pred_t)

            dice_pred+=dice_pred_t
            iou_pred+=iou_pred_t
            

            torch.cuda.empty_cache()
            pbar.update()
    inference_time = (time.time() - end)/test_num
    print("inference_time",inference_time)
    dice_pred = dice_pred/test_num * 100.0
    iou_pred = iou_pred/test_num * 100.0
   
    np.set_printoptions(formatter={'float': '{:.2f}'.format})
    print ("dice_5folds:",dice_pred)
    print ("iou_5folds:",iou_pred)
    dice_pred_mean = dice_pred.mean()
    iou_pred_mean = iou_pred.mean()
    
    dice_pred_std = np.std(dice_pred,ddof=1)
    iou_pred_std = np.std(iou_pred,ddof=1)
    print ("dice: {:.2f}+{:.2f}".format(dice_pred_mean, dice_pred_std))
    print ("iou: {:.2f}+{:.2f}".format(iou_pred_mean, iou_pred_std))
    




