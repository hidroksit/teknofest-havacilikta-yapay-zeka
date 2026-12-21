class FrameContext:
    """Bir karenin paylasilan baglami. Goruntu ya hazir dizi (frame_bgr) olarak
    verilir ya da yoldan (frame_path) lazy okunur -- ikisi de desteklenir.

    image_url  : kare kimligi (kare no + tekrar-kare tespiti icin)
    video_name : oturum kimligi (degisince motion state sifirlanir)
    """
    def __init__(self, image_url="", video_name="", frame_bgr=None, frame_path=None, frame_no=-1):
        self.image_url = image_url or ""
        self.video_name = video_name or ""
        self.frame_no = frame_no
        self.image_path = frame_path
        self._image = frame_bgr

    @property
    def image(self):
        if self._image is None and self.image_path:
            import cv2
            self._image = cv2.imread(self.image_path)
        return self._image
