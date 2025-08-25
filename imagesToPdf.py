import os
import logging
from typing import List, Optional
from PIL import Image
import convertapi

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFConverter:
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('CONVERT_API')
        if not self.api_key:
            raise ValueError("ConvertAPI key not found. Set CONVERT_API environment variable.")
        
        convertapi.api_secret = self.api_key
    
    def convert_images_to_pdf(self, image_paths: List[str], output_path: str = './manga_output.pdf') -> str:
       
        if not image_paths:
            raise ValueError("No image paths provided")
        
        missing_files = []
        for path in image_paths:
            if not os.path.exists(path):
                missing_files.append(path)
        
        if missing_files:
            raise FileNotFoundError(f"Missing image files: {missing_files}")
        
        logger.info(f"Converting {len(image_paths)} images to PDF...")
        
        try:
            result = convertapi.convert('pdf', {
                'Files': image_paths
            }, from_format='images')
            
            
            result.file.save(output_path)
            
            logger.info(f"PDF created successfully: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"PDF conversion failed: {e}")
            raise RuntimeError(f"Failed to convert images to PDF: {e}")
    
    def optimize_images_for_pdf(self, image_paths: List[str], max_size: tuple = (1200, 1600)) -> List[str]:
       
        optimized_paths = []
        
        for i, path in enumerate(image_paths):
            try:
                with Image.open(path) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    if img.size[0] > max_size[0] or img.size[1] > max_size[1]:
                        img.thumbnail(max_size, Image.Resampling.LANCZOS)
                        logger.info(f"Resized {path} from original size to {img.size}")
                    
                    opt_path = path.replace('.png', '_opt.png')
                    img.save(opt_path, 'PNG', optimize=True)
                    optimized_paths.append(opt_path)
                    
            except Exception as e:
                logger.warning(f"Failed to optimize {path}: {e}. Using original.")
                optimized_paths.append(path)
        
        return optimized_paths

class LocalPDFConverter:
    
    @staticmethod
    def convert_images_to_pdf_local(image_paths: List[str], output_path: str = './manga_local.pdf') -> str:
       
        if not image_paths:
            raise ValueError("No image paths provided")
        
        logger.info(f"Converting {len(image_paths)} images to PDF locally...")
        
        try:
            images = []
            
            for path in image_paths:
                if not os.path.exists(path):
                    logger.warning(f"Skipping missing file: {path}")
                    continue
                
                with Image.open(path) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    max_size = (1200, 1600)
                    if img.size[0] > max_size[0] or img.size[1] > max_size[1]:
                        img.thumbnail(max_size, Image.Resampling.LANCZOS)
                    
                    images.append(img.copy())
            
            if not images:
                raise RuntimeError("No valid images found")
            
            if len(images) == 1:
                images[0].save(output_path, 'PDF')
            else:
                images[0].save(output_path, 'PDF', save_all=True, append_images=images[1:])
            
            logger.info(f"Local PDF created: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Local PDF conversion failed: {e}")
            raise RuntimeError(f"Failed to create PDF locally: {e}")

def auto_collect_panels(images_dir: str = './images') -> List[str]:
   
    if not os.path.exists(images_dir):
        logger.warning(f"Images directory not found: {images_dir}")
        return []
    
    panel_files = []
    for filename in os.listdir(images_dir):
        if (filename.endswith('.png') and 
            not filename.endswith('_raw.png') and 
            not filename.endswith('_opt.png')):
            panel_files.append(os.path.join(images_dir, filename))
    
    panel_files.sort()
    
    logger.info(f"Found {len(panel_files)} panel images in {images_dir}")
    return panel_files

def convert_manga_to_pdf(image_paths: Optional[List[str]] = None, 
                        output_path: str = './manga.pdf',
                        use_local: bool = False) -> str:
   
    if image_paths is None:
        image_paths = auto_collect_panels()
    
    if not image_paths:
        raise ValueError("No images found for PDF conversion")
    
    if use_local:
        converter = LocalPDFConverter()
        return converter.convert_images_to_pdf_local(image_paths, output_path)
    else:
        converter = PDFConverter()
        return converter.convert_images_to_pdf(image_paths, output_path)

if __name__ == '__main__':
    try:
        pdf_path = convert_manga_to_pdf(output_path='./example_manga.pdf')
        print(f" Manga PDF created: {pdf_path}")
        
    except Exception as e:
        print(f"Error: {e}")