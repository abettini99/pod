# -*- coding: utf-8 -*-
"""
Created on Fri Jan  5 14:27:57 2024

@author: luukhendriksen
"""
import cv2
import os
import argparse
import re

def create_video(imageFolder, videoName='output_video.mp4', fps=30, imagePrefix='T'):
   
    ## Get images to create video
    images = os.listdir(imageFolder)
    images = [image for image in images if imagePrefix in image.split('.')[0]] # .split('.')[0] removes extension
    images.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
    for i, image in enumerate(images):
        images[i] = os.path.join(imageFolder, image)
    #images = images[1200:]

    ## Calculate frame specifications
    frame = cv2.imread(images[0])
    height, width, layers = frame.shape

    ## Create video
    video = cv2.VideoWriter(videoName, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    ## Loop through all images
    for image in images:
        print(f'writing {image} to video')
        video.write(cv2.imread(image))

    ## Save video
    cv2.destroyAllWindows()
    video.release()

if __name__ == "__main__":

    #### ====== ####
    #### Parser ####
    #### ====== ####
    parser = argparse.ArgumentParser(description = "Create an mp4 file from pngs stored in an animation folder", epilog = "Modified by Andrea Bettini")

    # Adding the arguments to the parser
    parser.add_argument("imgpath",   help = "Path to image folder for the video maker", type = str, default='./animation')
    parser.add_argument("oname",     help = "Name of output video", type = str, default='output.mp4')
    parser.add_argument('-p',   '--filePrefix',
                        type    = str,
                        help    = "Image prefix in case there are different files in the folder",
                        default = 'T'
                       )
    parser.add_argument('-f',   '--fps',
                        type    = int,
                        help    = "Number of frames per second for the output video",
                        default = 15
                       )

    # Parse arguments
    args = parser.parse_args()

    #### ==== ####
    #### Main ####
    #### ==== ####
    imageFolder     = args.imgpath 
    outputVideoName = args.oname 
    fps             = args.fps
    filePrefix      = args.filePrefix

    create_video(imageFolder, outputVideoName, fps, filePrefix)
