
# Results Saving Format and Cleaning the Files After the Result

Currently we are saving the results in some format. Now we need to save a separate result for every single image. Currently we are looking at the format of the json file in @/gcs2vm and updating it. We will not do this from now on. 

The sole purpose of the files in the @/gcs2vm are to just look at the image path and download them (Also looking at the model_type) Do not edit anything in that file. The file's purpose is just to download the images. 

Now we need to save the results according to this format only: I am taking this json to explain you the format of saving our results - @WMS_2C-CF-67-A6-D7-05_20250708_121055.json. **The file is just taken as an example**

1. For Bar Usecase - 
- mac_id - The mac id is the first part of the file name for e.g. WMS_2C-CF-67-A6-D7-05
- date - The date is the one you will be getting in the file name in the YYYYMMDD_HHMMSS format 
for e.g. 20250708_121055
- image_path - This will be there in the json file for e.g. gs://soaire_imagedata/WMS_2C-CF-67-A6-D7-05/20250708/DT20250708_TM121055_MC2CCF67A6D705.jpg
- sku_name - This name will be predicted by our single bar model (.pth). Look at @config.py 
- sku_confidence - This will be the confidence score obtained from our single bar model 
- lid_condition - Default "on" (since lid usecase removed, kept for BQ schema compatibility)
- lid_condition_confidence - Default 100 (as a percentage, kept for BQ schema compatibility)
- predicted_time - This is the time of prediction. For e.g. if the Image was predicted on 25th July 2025 at 3:39:01 PM then the predicted time will be 20250725_15:39:01 in the YYYYMMDD_HHMMSS format 
- model_used - mention which model file was used 
- status - completed or not processs (in the real case this has to be completed)

2. Restaurant Usecase - Removed. Only bar usecase is supported now.

This is format for the saving of the inference results. No consolidated results, no format of the json file we did before. 1 Image Predicted - Result of that 1 image saved in the following format. Only 1 Result per Image. Example Senerio : If there are 10 json files and in those 10 json file we have 50 images so, 

1. In temp folder there will be 50 images downloaded with their name (if the image path is - gs://soaire_imagedata/WMS_88-A2-9E-0E-1F-13/20250706 DT20250706_TM173226_MC88A29E0E1F13_WT424_TC27_TX30_RN998_DW425.jpg then the image name will be WMS_88-A2-9E-0E-1F-13/20250706 DT20250706_TM173226) **The file is just taken as an example**

2. The inference of all the images will happen according to the model_type and then the results will be saved. 

3. Now in our Example Senerio there were 50 images downloaded, hence our results file will have 50 results, one for each file. The json file of the image result will be having their uniuqe name. Same as that we did in temp.(if the image path is - gs://soaire_imagedata/WMS_88-A2-9E-0E-1F-13/20250706 DT20250706_TM173226_MC88A29E0E1F13_WT424_TC27_TX30_RN998_DW425.jpg then the image name will be WMS_88-A2-9E-0E-1F-13/20250706 DT20250706_TM173226) **The file is just taken as an example**

4. One the result of the image is there in the @/results folder then we can safely delete the image from temp and it's gcs2vm 

5. Cleaning up all the files after uploading (gcs2vm, temp) - Cleaning of the files should only happen after the results are uploaded in our results folder. The files that are uploaded should only be cleaned. You have to clean the files, not the folders. If you clean the entire folder there might be a case where you would delete the files that are not processed. 

# Do not use any emojis in our code.  