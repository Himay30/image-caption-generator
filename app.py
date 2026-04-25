from flask import Flask, render_template_string, request
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from gtts import gTTS
from googletrans import Translator
import os

app = Flask(__name__)

# Load models
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
translator = Translator()

# 🎨 BEAUTIFUL BLACK + PURPLE UI
HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>AI Caption Generator</title>
    <style>
        body {
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #0f0f0f, #1a0033);
            color: white;
            text-align: center;
        }

        .container {
            margin-top: 60px;
            background: rgba(20, 20, 20, 0.95);
            padding: 30px;
            border-radius: 20px;
            width: 400px;
            margin-left: auto;
            margin-right: auto;
            box-shadow: 0 0 25px #7a00ff;
        }

        h2 {
            color: #c084fc;
            margin-bottom: 20px;
        }

        input, select {
            padding: 10px;
            margin: 10px;
            border-radius: 10px;
            border: none;
            width: 80%;
            outline: none;
        }

        button {
            padding: 10px 20px;
            background: #7a00ff;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            transition: 0.3s;
            margin-top: 10px;
        }

        button:hover {
            background: #a855f7;
            box-shadow: 0 0 15px #a855f7;
        }

        img {
            margin-top: 20px;
            border-radius: 15px;
            box-shadow: 0 0 15px #7a00ff;
        }

        audio {
            margin-top: 15px;
        }

        .caption-box {
            margin-top: 20px;
            background: #1f1f1f;
            padding: 15px;
            border-radius: 12px;
            color: #e0e0e0;
        }
    </style>
</head>

<body>
    <div class="container">
        <h2>✨ AI Image Caption Generator</h2>

        <form method="POST" enctype="multipart/form-data">
            <input type="file" name="image" required><br>

            <select name="lang">
                <option value="en">English</option>
                <option value="hi">Hindi</option>
                <option value="fr">French</option>
                <option value="es">Spanish</option>
            </select><br>

            <button type="submit">Generate Caption</button>
        </form>

        {% if caption %}
            <div class="caption-box">
                <h3>Caption:</h3>
                <p>{{ caption }}</p>
            </div>

            <img src="{{ image_path }}" width="300"><br>

            <audio controls>
                <source src="{{ audio_path }}" type="audio/mpeg">
            </audio>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def index():
    caption = None
    image_path = None
    audio_path = None

    if request.method == 'POST':
        file = request.files['image']
        lang = request.form['lang']

        if file:
            os.makedirs("static", exist_ok=True)

            # Save image
            image_path = os.path.join("static", file.filename)
            file.save(image_path)

            # Generate caption
            image = Image.open(image_path).convert('RGB')
            inputs = processor(image, return_tensors="pt")
            out = model.generate(**inputs)
            caption_en = processor.decode(out[0], skip_special_tokens=True)

            # Translate
            if lang != "en":
                caption = translator.translate(caption_en, dest=lang).text
            else:
                caption = caption_en

            # Text to Speech
            tts = gTTS(text=caption, lang=lang)
            audio_path = os.path.join("static", "output.mp3")
            tts.save(audio_path)

    return render_template_string(HTML, caption=caption, image_path=image_path, audio_path=audio_path)

if __name__ == '__main__':
    app.run(debug=True)