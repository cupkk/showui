import ast
import pdb
import numpy as np
from PIL import Image, ImageDraw
from gradio_client import Client, handle_file

SHOWUI_HUGGINGFACE_SOURCE = "showlab/ShowUI"
SHOWUI_HUGGINGFACE_MODEL = "showlab/ShowUI-2B"
SHOWUI_HUGGINGFACE_API = "/on_submit"

class ShowUIProvider:
    """
    The ShowUI provider is used to make calls to ShowUI.

    中文说明：
    这个类不是本地加载模型，而是通过 Hugging Face Spaces 上的 Gradio
    demo 发起远程推理请求。适合没有 GPU 时先跑通“截图 + 指令 -> 点击坐标”
    的最小闭环。面试里可以把它理解成一个轻量 client，不涉及训练和权重加载。
    """

    def __init__(self):
        self.client = Client(SHOWUI_HUGGINGFACE_SOURCE)

    def extract_norm_point(self, response, image_url):
        # Gradio 返回的坐标是归一化坐标，例如 [0.49, 0.42]。
        # GUI 自动化真正点击屏幕时通常需要像素坐标，因此这里乘以图像宽高。
        if isinstance(image_url, str):
            image = Image.open(image_url)
        else:
            image = Image.fromarray(np.uint8(image_url))
        
        point = ast.literal_eval(response)
        if len(point) == 2:
            x, y = point[0] * image.width, point[1] * image.height
            return x, y
        else:
            return None

    def call(self, prompt, image_data):
        # API 参数需要和 Hugging Face Space 中暴露的 /on_submit 接口一致。
        # result[1] 是模型输出的文本坐标，result[0][0]['image'] 是画点后的结果图路径。
        result = self.client.predict(
            image=handle_file(image_data),
            query=prompt,
            iterations=1,
            is_example_image="False",
            api_name=SHOWUI_HUGGINGFACE_API,
        )
        pred = result[1]
        img_url = result[0][0]['image']
        result = self.extract_norm_point(pred, img_url)
        return result

if __name__ == "__main__":
    showuiprovider = ShowUIProvider()
    img_url = "examples/chrome.png"
    query = "search box"
    pdb.set_trace()
    result = showuiprovider.call(query, img_url)
    print(result)
