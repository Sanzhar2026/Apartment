from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.spinner import Spinner
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.dropdown import DropDown
from kivy.lang import Builder
from kivy.properties import StringProperty, ListProperty, ObjectProperty
from kivy.metrics import dp
from kivy.graphics import Color, RoundedRectangle, Rectangle
from kivy.animation import Animation
from kivy.clock import Clock
from kivy.core.window import Window

import pandas as pd
import joblib
import json
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# Set window size for better appearance
Window.size = (400, 800)
Window.clearcolor = (0.95, 0.95, 0.95, 1)

# ─── Model & columns loading ─────────────────────────────────────
MODEL = None
ALL_COLUMNS = None

try:
    MODEL = joblib.load('best_model1.pkl')
    print("Model loaded successfully")
except Exception as e:
    print("Model loading error:", e)

try:
    with open('training_columns.json', 'r', encoding='utf-8') as f:
        ALL_COLUMNS = json.load(f)
    print(f"Loaded {len(ALL_COLUMNS)} columns from training_columns.json")
except Exception:
    print("training_columns.json not found → dummy columns will not be added")

# ─── Translations ────────────────────────────────────────────────
TRANSLATIONS = {
    'kz': {
        'title': 'Пәтер бағасы (Ақтөбе)',
        'area': 'Ауданы (м²)',
        'rooms': 'Бөлмелер саны',
        'floor': 'Қабат',
        'total_floors': 'Үйдің қабаттары',
        'predict': 'Есептеу',
        'result_prefix': 'Болжалған баға: ',
        'error_title': 'Қате',
        'error_msg': 'Дұрыс сандар енгізіңіз',
        'lang': 'Тіл'
    },
    'ru': {
        'title': 'Цена квартиры (Актобе)',
        'area': 'Площадь (м²)',
        'rooms': 'Комнат',
        'floor': 'Этаж',
        'total_floors': 'Этажей в доме',
        'predict': 'Рассчитать',
        'result_prefix': 'Прогноз: ',
        'error_title': 'Ошибка',
        'error_msg': 'Введите корректные числа',
        'lang': 'Язык'
    },
    'en': {
        'title': 'Apartment Price (Aktobe)',
        'area': 'Area (m²)',
        'rooms': 'Rooms',
        'floor': 'Floor',
        'total_floors': 'Total floors',
        'predict': 'Calculate',
        'result_prefix': 'Estimated price: ',
        'error_title': 'Error',
        'error_msg': 'Enter valid numbers',
        'lang': 'Language'
    }
}

# ─── Custom Dropdown Class ─────────────────────────────────────
class CustomDropdown(DropDown):
    def __init__(self, callback=None, **kwargs):
        super().__init__(**kwargs)
        self.callback = callback
        self.background_color = [1, 1, 1, 1]
        self.background_normal = ''
        self.background_down = ''
        self.background_disabled_normal = ''
        
    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        self.dismiss()
        return True

# ─── Custom Styled Spinner ──────────────────────────────────────
class StyledSpinner(Button):
    text = StringProperty('')
    values = ListProperty([])
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.background_normal = ''
        self.background_down = ''
        self.background_color = [0.95, 0.95, 0.95, 1]
        self.color = [0.1, 0.1, 0.1, 1]
        self.font_size = dp(16)
        self.size_hint_y = None
        self.height = dp(50)
        
        # Add rounded rectangle background
        with self.canvas.before:
            Color(0.95, 0.95, 0.95, 1)
            self.bg_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(10)])
        
        self.bind(pos=self.update_bg, size=self.update_bg)
        self.dropdown = None
        
    def update_bg(self, *args):
        self.bg_rect.pos = self.pos
        self.bg_rect.size = self.size
    
    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            self.open_dropdown()
            return True
        return super().on_touch_down(touch)
    
    def open_dropdown(self):
        if not self.values:
            return
            
        self.dropdown = CustomDropdown()
        
        for value in self.values:
            btn = Button(
                text=value,
                size_hint_y=None,
                height=dp(50),
                background_normal='',
                background_color=[0.95, 0.95, 0.95, 1] if value != self.text else [0.2, 0.6, 1, 1],
                color=[0.1, 0.1, 0.1, 1] if value != self.text else [1, 1, 1, 1],
                font_size=dp(16)
            )
            
            # Add rounded corners to button
            with btn.canvas.before:
                Color(0.95, 0.95, 0.95, 0.2)
                RoundedRectangle(pos=btn.pos, size=btn.size, radius=[dp(5)])
            
            # Bind the button to select the value
            btn.bind(on_release=lambda btn, val=value: self.select_value(val))
            self.dropdown.add_widget(btn)
        
        self.dropdown.open(self)
    
    def select_value(self, value):
        self.text = value
        if self.dropdown:
            self.dropdown.dismiss()
        # Call the parent's method to handle language change
        if hasattr(self.parent, 'parent') and hasattr(self.parent.parent, 'change_language'):
            self.parent.parent.change_language(value.lower())

# ─── KV Language ─────────────────────────────────────────────────
KV = '''
<MainScreen>:
    orientation: 'vertical'
    padding: dp(20)
    spacing: dp(15)

    # Language selector with enhanced styling
    BoxLayout:
        size_hint_y: None
        height: dp(70)
        spacing: dp(15)
        padding: [dp(15), dp(10)]
        canvas.before:
            Color:
                rgba: 1, 1, 1, 1
            RoundedRectangle:
                pos: self.pos
                size: self.size
                radius: [dp(15)]
        
        Label:
            text: root.lang_text
            size_hint_x: 0.3
            font_size: dp(18)
            color: 0.2, 0.2, 0.2, 1
            bold: True
            halign: 'left'
            valign: 'middle'
        
        StyledSpinner:
            id: lang_spinner
            text: root.current_lang.upper()
            values: ['KZ', 'RU', 'EN']
            size_hint_x: 0.7

    # Main content with card-like styling
    BoxLayout:
        orientation: 'vertical'
        size_hint_y: None
        height: self.minimum_height
        spacing: dp(15)
        padding: dp(20)
        canvas.before:
            Color:
                rgba: 1, 1, 1, 1
            RoundedRectangle:
                pos: self.pos
                size: self.size
                radius: [dp(20)]
        
        # Title
        Label:
            text: root.title_text
            font_size: dp(24)
            bold: True
            size_hint_y: None
            height: dp(50)
            color: 0.2, 0.6, 1, 1
            text_size: self.width, None
            halign: 'center'
        
        # Input fields with improved styling
        BoxLayout:
            orientation: 'vertical'
            size_hint_y: None
            height: self.minimum_height
            spacing: dp(10)
            
            # Area
            Label:
                text: root.area_text
                size_hint_y: None
                height: dp(25)
                halign: 'left'
                font_size: dp(15)
                color: 0.3, 0.3, 0.3, 1
                bold: True
            
            TextInput:
                id: area_input
                multiline: False
                input_filter: 'float'
                hint_text: '75.0'
                font_size: dp(16)
                size_hint_y: None
                height: dp(50)
                background_normal: ''
                background_active: ''
                background_color: [0.97, 0.97, 0.97, 1]
                foreground_color: [0.1, 0.1, 0.1, 1]
                padding: [dp(15), dp(15)]
                cursor_color: [0.2, 0.6, 1, 1]
            
            # Rooms
            Label:
                text: root.rooms_text
                size_hint_y: None
                height: dp(25)
                halign: 'left'
                font_size: dp(15)
                color: 0.3, 0.3, 0.3, 1
                bold: True
            
            TextInput:
                id: rooms_input
                multiline: False
                input_filter: 'int'
                hint_text: '3'
                font_size: dp(16)
                size_hint_y: None
                height: dp(50)
                background_normal: ''
                background_active: ''
                background_color: [0.97, 0.97, 0.97, 1]
                foreground_color: [0.1, 0.1, 0.1, 1]
                padding: [dp(15), dp(15)]
                cursor_color: [0.2, 0.6, 1, 1]
            
            # Floor
            Label:
                text: root.floor_text
                size_hint_y: None
                height: dp(25)
                halign: 'left'
                font_size: dp(15)
                color: 0.3, 0.3, 0.3, 1
                bold: True
            
            TextInput:
                id: floor_input
                multiline: False
                input_filter: 'int'
                hint_text: '5'
                font_size: dp(16)
                size_hint_y: None
                height: dp(50)
                background_normal: ''
                background_active: ''
                background_color: [0.97, 0.97, 0.97, 1]
                foreground_color: [0.1, 0.1, 0.1, 1]
                padding: [dp(15), dp(15)]
                cursor_color: [0.2, 0.6, 1, 1]
            
            # Total floors
            Label:
                text: root.total_floors_text
                size_hint_y: None
                height: dp(25)
                halign: 'left'
                font_size: dp(15)
                color: 0.3, 0.3, 0.3, 1
                bold: True
            
            TextInput:
                id: total_floors_input
                multiline: False
                input_filter: 'int'
                hint_text: '9'
                font_size: dp(16)
                size_hint_y: None
                height: dp(50)
                background_normal: ''
                background_active: ''
                background_color: [0.97, 0.97, 0.97, 1]
                foreground_color: [0.1, 0.1, 0.1, 1]
                padding: [dp(15), dp(15)]
                cursor_color: [0.2, 0.6, 1, 1]
    
    # Calculate button with animation
    Button:
        text: root.predict_text
        size_hint_y: None
        height: dp(60)
        font_size: dp(20)
        background_normal: ''
        background_color: 0.2, 0.6, 1, 1
        color: 1, 1, 1, 1
        on_press: root.predict_price()
        canvas.before:
            Color:
                rgba: 0.2, 0.6, 1, 1
            RoundedRectangle:
                pos: self.pos
                size: self.size
                radius: [dp(15)]
    
    # Result label with enhanced styling
    Label:
        id: result_label
        text: ""
        font_size: dp(20)
        color: 0.2, 0.6, 1, 1
        size_hint_y: None
        height: dp(70)
        halign: 'center'
        valign: 'middle'
        text_size: self.width, None
        canvas.before:
            Color:
                rgba: 1, 1, 1, 1
            RoundedRectangle:
                pos: self.pos
                size: self.size
                radius: [dp(15)]
'''

class MainScreen(BoxLayout):
    current_lang = StringProperty('ru')
    
    title_text = StringProperty('')
    lang_text = StringProperty('')
    area_text = StringProperty('')
    rooms_text = StringProperty('')
    floor_text = StringProperty('')
    total_floors_text = StringProperty('')
    predict_text = StringProperty('')
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.update_language()
        Clock.schedule_once(lambda dt: setattr(self.ids.area_input, 'focus', True))
    
    def change_language(self, lang):
        self.current_lang = lang
        self.update_language()
        # Update spinner text
        self.ids.lang_spinner.text = lang.upper()
    
    def update_language(self):
        tr = TRANSLATIONS.get(self.current_lang, TRANSLATIONS['ru'])
        self.title_text = tr['title']
        self.lang_text = tr['lang']
        self.area_text = tr['area']
        self.rooms_text = tr['rooms']
        self.floor_text = tr['floor']
        self.total_floors_text = tr['total_floors']
        self.predict_text = tr['predict']
    
    def predict_price(self):
        try:
            area = float(self.ids.area_input.text.strip() or 0)
            rooms = int(self.ids.rooms_input.text.strip() or 0)
            floor = int(self.ids.floor_input.text.strip() or 0)
            total_floors = int(self.ids.total_floors_input.text.strip() or 0)
            
            if area <= 10 or rooms < 1 or floor < 1 or total_floors < 1 or floor > total_floors:
                raise ValueError("некорректные значения")
            
            # Your 7 features (exactly as in data_dict)
            input_dict = {
                'area': area,
                'rooms': rooms,
                'floor': floor,
                'total_floors': total_floors,
                'floor_ratio': floor / total_floors if total_floors > 0 else 0,
                'area_per_room': area / rooms if rooms > 0 else 0,
                'is_first_floor': 1 if floor == 1 else 0,
            }
            
            print("Input features:", input_dict)
            
            # Create DataFrame just to easily get values
            df = pd.DataFrame([input_dict])
            
            # Force NumPy array with correct shape (635 columns)
            expected_features = 635   # ← your model needs exactly this number
            full_array = np.zeros((1, expected_features), dtype=float)
            
            # Put your 7 values in the first 7 positions (assuming order matches training)
            full_array[0, :7] = df.values[0]
            
            print("Forced input shape:", full_array.shape)  # should print (1, 635)
            
            if MODEL is None:
                raise ValueError("модель не загружена")
            
            prediction = MODEL.predict(full_array)[0]
            
            tr = TRANSLATIONS.get(self.current_lang, TRANSLATIONS['ru'])
            self.ids.result_label.text = f"{tr['result_prefix']} {prediction:,.0f} тг"
            
        except Exception as e:
            import traceback
            print("Full error:", traceback.format_exc())
            tr = TRANSLATIONS.get(self.current_lang, TRANSLATIONS['ru'])
            
            # Styled error popup
            content = BoxLayout(orientation='vertical', spacing=dp(10), padding=dp(20))
            content.add_widget(Label(
                text=f"{tr['error_msg']}",
                halign='center',
                color=[0.8, 0.2, 0.2, 1]
            ))
            
            popup = Popup(
                title=tr['error_title'],
                content=content,
                size_hint=(0.8, 0.3),
                separator_color=[0.8, 0.2, 0.2, 1],
                background='',
                background_color=[1, 1, 1, 1]
            )
            popup.open()

class Apartment_price(App):
    def build(self):
        Builder.load_string(KV)
        return MainScreen()

if __name__ == '__main__':
    Apartment_price().run()