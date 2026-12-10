import os
import json
import threading

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.graphics import Color, RoundedRectangle


# ==========================================
# THEME
# ==========================================

BG = (0.97, 0.96, 0.94, 1)
WHITE = (1, 1, 1, 1)
PURPLE = (0.43, 0.34, 0.57, 1)
LAVENDER = (0.91, 0.88, 0.96, 1)
DARK = (0.19, 0.18, 0.23, 1)
MUTED = (0.52, 0.50, 0.55, 1)
GREEN = (0.30, 0.55, 0.40, 1)
RED = (0.65, 0.25, 0.25, 1)

GEMINI_MODEL = "gemini-3.1-flash-lite"


# ==========================================
# REUSABLE COMPONENTS
# ==========================================

class TextLabel(Label):

    def __init__(self, **kwargs):
        kwargs.setdefault("color", DARK)
        kwargs.setdefault("font_size", sp(14))
        kwargs.setdefault("halign", "left")
        kwargs.setdefault("valign", "middle")

        super().__init__(**kwargs)
        self.bind(size=self.update_text_size)
        self.update_text_size()

    def update_text_size(self, *args):
        self.text_size = (self.width, None)


class Card(BoxLayout):

    def __init__(self, bg=WHITE, radius=20, **kwargs):
        super().__init__(**kwargs)

        self.radius = dp(radius)

        with self.canvas.before:
            Color(*bg)
            self.shape = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[self.radius]
            )

        self.bind(pos=self.update_shape, size=self.update_shape)

    def update_shape(self, *args):
        self.shape.pos = self.pos
        self.shape.size = self.size


class FeatureCard(Card):

    def __init__(self, number, title, subtitle, **kwargs):
        super().__init__(
            bg=WHITE,
            orientation="vertical",
            padding=dp(16),
            spacing=dp(5),
            size_hint_y=None,
            height=dp(140),
            **kwargs
        )

        self.add_widget(TextLabel(
            text=number,
            color=PURPLE,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(22)
        ))

        self.add_widget(TextLabel(
            text=f"[b]{title}[/b]",
            markup=True,
            font_size=sp(16),
            size_hint_y=None,
            height=dp(30)
        ))

        self.add_widget(TextLabel(
            text=subtitle,
            color=MUTED,
            font_size=sp(11),
            size_hint_y=None,
            height=dp(24)
        ))


def make_scroll_content():

    scroll = ScrollView(
        do_scroll_x=False,
        bar_width=dp(3)
    )

    content = BoxLayout(
        orientation="vertical",
        padding=[dp(22), dp(20), dp(22), dp(28)],
        spacing=dp(18),
        size_hint_y=None
    )

    content.bind(
        minimum_height=content.setter("height")
    )

    scroll.add_widget(content)

    return scroll, content


def data_file(filename):

    return os.path.join(
        App.get_running_app().user_data_dir,
        filename
    )


def load_json(filename):

    path = data_file(filename)

    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
                if isinstance(data, list):
                    return data
    except (OSError, json.JSONDecodeError):
        pass

    return []


def save_json(filename, data):

    path = data_file(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=True)


# ==========================================
# HOME SCREEN
# ==========================================

class HomeScreen(Screen):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        scroll, content = make_scroll_content()

        content.add_widget(TextLabel(
            text="A CALMER WAY TO GET THINGS DONE",
            color=PURPLE,
            font_size=sp(10),
            bold=True,
            size_hint_y=None,
            height=dp(24)
        ))

        content.add_widget(TextLabel(
            text="[b]Make space for\nwhat matters.[/b]",
            markup=True,
            font_size=sp(31),
            size_hint_y=None,
            height=dp(100)
        ))

        content.add_widget(TextLabel(
            text="Your ideas, plans and everyday tasks, "
                 "all in one thoughtful space.",
            color=MUTED,
            font_size=sp(13),
            size_hint_y=None,
            height=dp(48)
        ))

        ai_card = Card(
            bg=LAVENDER,
            orientation="vertical",
            padding=dp(21),
            spacing=dp(12),
            size_hint_y=None,
            height=dp(205)
        )

        ai_card.add_widget(TextLabel(
            text="YOUR PERSONAL ASSISTANT",
            color=PURPLE,
            font_size=sp(10),
            bold=True,
            size_hint_y=None,
            height=dp(23)
        ))

        ai_card.add_widget(TextLabel(
            text="[b]Hello, I'm AURA.[/b]",
            markup=True,
            font_size=sp(23),
            size_hint_y=None,
            height=dp(38)
        ))

        ai_card.add_widget(TextLabel(
            text="Think out loud, ask questions, "
                 "or turn your ideas into action.",
            color=DARK,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(40)
        ))

        chat_button = Button(
            text="Start a conversation",
            font_size=sp(13),
            bold=True,
            color=WHITE,
            background_normal="",
            background_down="",
            background_color=PURPLE,
            size_hint_y=None,
            height=dp(45)
        )

        chat_button.bind(
            on_release=lambda *_: setattr(
                self.manager, "current", "chat"
            )
        )

        ai_card.add_widget(chat_button)
        content.add_widget(ai_card)

        content.add_widget(TextLabel(
            text="[b]Your everyday space[/b]",
            markup=True,
            font_size=sp(20),
            size_hint_y=None,
            height=dp(35)
        ))

        content.add_widget(TextLabel(
            text="A little organization goes a long way.",
            color=MUTED,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(24)
        ))

        self.features = GridLayout(
            cols=2,
            spacing=dp(12),
            size_hint_y=None,
            row_default_height=dp(140),
            row_force_default=True
        )

        self.features.bind(
            minimum_height=self.features.setter("height")
        )

        items = [
            ("01", "Smart Notes", "Save your ideas"),
            ("02", "My Tasks", "Stay organized"),
            ("03", "Daily Planner", "Plan your day"),
            ("04", "My Space", "Your preferences")
        ]

        for number, title, subtitle in items:
            self.features.add_widget(
                FeatureCard(number, title, subtitle)
            )

        content.add_widget(self.features)

        content.add_widget(TextLabel(
            text="A little more ease, every day.",
            color=MUTED,
            font_size=sp(11),
            halign="center",
            size_hint_y=None,
            height=dp(35)
        ))

        self.add_widget(scroll)


# ==========================================
# CHAT SCREEN
# ==========================================

class ChatScreen(Screen):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.chat_history = load_json("aura_chat.json")
        self.is_waiting = False

        layout = BoxLayout(
            orientation="vertical",
            padding=dp(18),
            spacing=dp(10)
        )

        layout.add_widget(TextLabel(
            text="[b]Your conversation[/b]",
            markup=True,
            font_size=sp(23),
            size_hint_y=None,
            height=dp(42)
        ))

        layout.add_widget(TextLabel(
            text="A little space to think out loud.",
            color=MUTED,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(25)
        ))

        self.messages = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            size_hint_y=None,
            padding=[0, dp(10)]
        )

        self.messages.bind(
            minimum_height=self.messages.setter("height")
        )

        self.message_scroll = ScrollView(
            do_scroll_x=False,
            bar_width=dp(3)
        )

        self.message_scroll.add_widget(self.messages)
        layout.add_widget(self.message_scroll)

        self.status_label = TextLabel(
            text="",
            color=PURPLE,
            font_size=sp(11),
            size_hint_y=None,
            height=dp(20)
        )

        layout.add_widget(self.status_label)

        input_row = BoxLayout(
            size_hint_y=None,
            height=dp(55),
            spacing=dp(8)
        )

        self.message_input = TextInput(
            hint_text="Write a message...",
            multiline=False,
            font_size=sp(14),
            padding=[dp(12), dp(15)],
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK,
            cursor_color=PURPLE
        )

        self.message_input.bind(
            on_text_validate=self.send_message
        )

        self.send_button = Button(
            text="Send",
            size_hint_x=None,
            width=dp(75),
            background_normal="",
            background_color=PURPLE,
            color=WHITE,
            font_size=sp(13),
            bold=True
        )

        self.send_button.bind(
            on_release=self.send_message
        )

        input_row.add_widget(self.message_input)
        input_row.add_widget(self.send_button)

        layout.add_widget(input_row)

        self.add_widget(layout)

        self.refresh_messages()

    def add_message(self, sender, message):

        self.chat_history.append({
            "role": sender,
            "text": message
        })

        try:
            save_json("aura_chat.json", self.chat_history)
        except OSError:
            pass

        self.refresh_messages()

    def refresh_messages(self):

        self.messages.clear_widgets()

        for item in self.chat_history:

            sender = item.get("role", "assistant")
            message = item.get("text", "")

            is_user = sender == "user"

            bubble = Card(
                bg=LAVENDER if is_user else WHITE,
                orientation="vertical",
                padding=dp(12),
                size_hint=(0.88, None)
            )

            bubble.pos_hint = {
                "right": 1
            } if is_user else {
                "x": 0
            }

            bubble.add_widget(TextLabel(
                text="You" if is_user else "AURA",
                color=PURPLE,
                font_size=sp(10),
                bold=True,
                size_hint_y=None,
                height=dp(18)
            ))

            message_label = TextLabel(
                text=message,
                color=DARK,
                font_size=sp(13),
                size_hint_y=None
            )

            message_label.bind(
                texture_size=lambda instance, value:
                    setattr(instance, "height", value[1] + dp(8))
            )

            bubble.add_widget(message_label)

            bubble.bind(
                minimum_height=bubble.setter("height")
            )

            self.messages.add_widget(bubble)

        Clock.schedule_once(
            lambda dt: setattr(
                self.message_scroll,
                "scroll_y",
                0
            ),
            0.1
        )

    def send_message(self, *args):

        if self.is_waiting:
            return

        message = self.message_input.text.strip()

        if not message:
            return

        self.message_input.text = ""
        self.add_message("user", message)

        self.is_waiting = True
        self.send_button.disabled = True
        self.status_label.text = "AURA is thinking..."

        threading.Thread(
            target=self.get_ai_response,
            args=(message,),
            daemon=True
        ).start()

    def get_ai_response(self, message):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            Clock.schedule_once(
                lambda dt: self.show_error(
                    "GEMINI_API_KEY is not configured."
                )
            )
            return

        try:
            from google import genai

            client = genai.Client(api_key=api_key)

            conversation = []

            for item in self.chat_history[-20:]:

                role = item.get("role", "assistant")
                text = item.get("text", "")

                conversation.append({
                    "role": "user" if role == "user" else "model",
                    "parts": [{"text": text}]
                })

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=conversation,
                config={
                    "system_instruction": (
                        "You are AURA, a warm, intelligent and helpful "
                        "personal AI companion. Be friendly, clear, "
                        "respectful and practical. Give useful answers "
                        "without unnecessary long explanations."
                    )
                }
            )

            answer = response.text or "I could not generate a response."

            Clock.schedule_once(
                lambda dt: self.show_response(answer)
            )

        except Exception as error:

            error_text = str(error)

            if "API_KEY_INVALID" in error_text or "API key not valid" in error_text:
                friendly_error = "Your Gemini API key is invalid."

            elif "404" in error_text:
                friendly_error = "The selected Gemini model is unavailable."

            elif "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                friendly_error = "Gemini request limit reached. Please try later."

            else:
                friendly_error = "Connection error: " + error_text[:250]

            Clock.schedule_once(
                lambda dt: self.show_error(friendly_error)
            )

    def show_response(self, answer):

        self.add_message("assistant", answer)

        self.is_waiting = False
        self.send_button.disabled = False
        self.status_label.text = ""

    def show_error(self, message):

        self.is_waiting = False
        self.send_button.disabled = False
        self.status_label.text = message


# ==========================================
# SMART NOTES
# ==========================================

class NotesScreen(Screen):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.notes = load_json("aura_notes.json")
        self.editing_index = None

        root = BoxLayout(
            orientation="vertical",
            padding=dp(18),
            spacing=dp(10)
        )

        root.add_widget(TextLabel(
            text="[b]Smart Notes[/b]",
            markup=True,
            font_size=sp(24),
            size_hint_y=None,
            height=dp(40)
        ))

        self.title_input = TextInput(
            hint_text="Note title",
            multiline=False,
            size_hint_y=None,
            height=dp(48),
            font_size=sp(14),
            padding=dp(12),
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK
        )

        root.add_widget(self.title_input)

        self.body_input = TextInput(
            hint_text="Write something...",
            multiline=True,
            size_hint_y=None,
            height=dp(100),
            font_size=sp(14),
            padding=dp(12),
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK
        )

        root.add_widget(self.body_input)

        self.status = TextLabel(
            text="",
            color=PURPLE,
            font_size=sp(11),
            size_hint_y=None,
            height=dp(20)
        )

        root.add_widget(self.status)

        self.save_button = Button(
            text="Save Note",
            size_hint_y=None,
            height=dp(44),
            background_normal="",
            background_color=PURPLE,
            color=WHITE
        )

        self.save_button.bind(on_release=self.save_note)
        root.add_widget(self.save_button)

        root.add_widget(TextLabel(
            text="[b]Your saved notes[/b]",
            markup=True,
            font_size=sp(18),
            size_hint_y=None,
            height=dp(30)
        ))

        self.notes_list = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            size_hint_y=None
        )

        self.notes_list.bind(
            minimum_height=self.notes_list.setter("height")
        )

        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(self.notes_list)
        root.add_widget(scroll)

        self.add_widget(root)
        self.refresh_notes()

    def save_note(self, *args):

        title = self.title_input.text.strip()
        body = self.body_input.text.strip()

        if not title or not body:
            self.status.text = "Enter a title and note."
            return

        note = {"title": title, "body": body}

        if self.editing_index is None:
            self.notes.append(note)
        else:
            self.notes[self.editing_index] = note

        try:
            save_json("aura_notes.json", self.notes)
        except OSError:
            self.status.text = "Unable to save note."
            return

        self.clear_editor()
        self.refresh_notes()
        self.status.text = "Note saved successfully."

    def edit_note(self, index):

        self.title_input.text = self.notes[index]["title"]
        self.body_input.text = self.notes[index]["body"]
        self.editing_index = index
        self.save_button.text = "Update Note"

    def delete_note(self, index):

        self.notes.pop(index)

        try:
            save_json("aura_notes.json", self.notes)
        except OSError:
            self.status.text = "Unable to save changes."
            return

        self.clear_editor()
        self.refresh_notes()
        self.status.text = "Note deleted."

    def clear_editor(self):

        self.title_input.text = ""
        self.body_input.text = ""
        self.editing_index = None
        self.save_button.text = "Save Note"

    def refresh_notes(self):

        self.notes_list.clear_widgets()

        if not self.notes:
            self.notes_list.add_widget(TextLabel(
                text="No notes yet. Create your first note.",
                color=MUTED,
                size_hint_y=None,
                height=dp(60)
            ))
            return

        for index, note in enumerate(self.notes):

            card = Card(
                orientation="vertical",
                padding=dp(12),
                spacing=dp(5),
                size_hint_y=None,
                height=dp(145)
            )

            card.add_widget(TextLabel(
                text=note["title"],
                color=PURPLE,
                bold=True,
                size_hint_y=None,
                height=dp(25)
            ))

            card.add_widget(TextLabel(
                text=note["body"],
                font_size=sp(12)
            ))

            actions = BoxLayout(
                size_hint_y=None,
                height=dp(30),
                spacing=dp(8)
            )

            edit = Button(
                text="Edit",
                background_normal="",
                background_color=LAVENDER,
                color=PURPLE
            )

            edit.bind(
                on_release=lambda instance, i=index: self.edit_note(i)
            )

            delete = Button(
                text="Delete",
                background_normal="",
                background_color=(0.96, 0.89, 0.89, 1),
                color=RED
            )

            delete.bind(
                on_release=lambda instance, i=index: self.delete_note(i)
            )

            actions.add_widget(edit)
            actions.add_widget(delete)
            card.add_widget(actions)

            self.notes_list.add_widget(card)


# ==========================================
# MY TASKS SCREEN
# ==========================================

class TasksScreen(Screen):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.tasks = load_json("aura_tasks.json")
        self.current_filter = "All"
        self.editing_index = None

        root = BoxLayout(
            orientation="vertical",
            padding=dp(18),
            spacing=dp(10)
        )

        root.add_widget(TextLabel(
            text="[b]My Tasks[/b]",
            markup=True,
            font_size=sp(25),
            size_hint_y=None,
            height=dp(40)
        ))

        root.add_widget(TextLabel(
            text="Make progress, one task at a time.",
            color=MUTED,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(25)
        ))

        self.title_input = TextInput(
            hint_text="What do you need to do?",
            multiline=False,
            size_hint_y=None,
            height=dp(46),
            font_size=sp(14),
            padding=dp(12),
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK
        )

        root.add_widget(self.title_input)

        self.description_input = TextInput(
            hint_text="Add a short description (optional)",
            multiline=True,
            size_hint_y=None,
            height=dp(65),
            font_size=sp(13),
            padding=dp(12),
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK
        )

        root.add_widget(self.description_input)

        self.date_input = TextInput(
            hint_text="Due date (e.g. 25 Nov 2026)",
            multiline=False,
            size_hint_y=None,
            height=dp(44),
            font_size=sp(13),
            padding=dp(12),
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK
        )

        root.add_widget(self.date_input)

        self.status_label = TextLabel(
            text="",
            color=PURPLE,
            font_size=sp(11),
            size_hint_y=None,
            height=dp(20)
        )

        root.add_widget(self.status_label)

        self.save_button = Button(
            text="Add Task",
            size_hint_y=None,
            height=dp(44),
            background_normal="",
            background_color=PURPLE,
            color=WHITE,
            bold=True
        )

        self.save_button.bind(on_release=self.save_task)
        root.add_widget(self.save_button)

        self.count_label = TextLabel(
            text="",
            color=PURPLE,
            bold=True,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(25)
        )

        root.add_widget(self.count_label)

        filters = BoxLayout(
            size_hint_y=None,
            height=dp(38),
            spacing=dp(6)
        )

        for name in ["All", "Pending", "Completed"]:

            button = Button(
                text=name,
                background_normal="",
                background_color=LAVENDER if name == "All" else WHITE,
                color=PURPLE,
                font_size=sp(11)
            )

            button.bind(
                on_release=lambda instance, value=name:
                    self.set_filter(value)
            )

            filters.add_widget(button)

        self.filter_buttons = filters
        root.add_widget(filters)

        self.task_list = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            size_hint_y=None
        )

        self.task_list.bind(
            minimum_height=self.task_list.setter("height")
        )

        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(self.task_list)
        root.add_widget(scroll)

        self.add_widget(root)
        self.refresh_tasks()

    def save_task(self, *args):

        title = self.title_input.text.strip()
        description = self.description_input.text.strip()
        due_date = self.date_input.text.strip()

        if not title:
            self.status_label.text = "Please enter a task title."
            return

        task = {
            "title": title,
            "description": description,
            "date": due_date,
            "completed": False
        }

        if self.editing_index is None:
            self.tasks.append(task)
            message = "Task added successfully."
        else:
            old_status = self.tasks[self.editing_index].get(
                "completed", False
            )
            task["completed"] = old_status
            self.tasks[self.editing_index] = task
            message = "Task updated successfully."

        try:
            save_json("aura_tasks.json", self.tasks)
        except OSError:
            self.status_label.text = "Unable to save task."
            return

        self.clear_editor()
        self.refresh_tasks()
        self.status_label.text = message

    def edit_task(self, index):

        task = self.tasks[index]

        self.title_input.text = task.get("title", "")
        self.description_input.text = task.get("description", "")
        self.date_input.text = task.get("date", "")

        self.editing_index = index
        self.save_button.text = "Update Task"

    def delete_task(self, index):

        self.tasks.pop(index)

        try:
            save_json("aura_tasks.json", self.tasks)
        except OSError:
            self.status_label.text = "Unable to save changes."
            return

        self.clear_editor()
        self.refresh_tasks()
        self.status_label.text = "Task deleted."

    def toggle_task(self, index):

        self.tasks[index]["completed"] = not self.tasks[index].get(
            "completed", False
        )

        save_json("aura_tasks.json", self.tasks)
        self.refresh_tasks()

    def set_filter(self, value):

        self.current_filter = value
        self.refresh_tasks()

    def clear_editor(self):

        self.title_input.text = ""
        self.description_input.text = ""
        self.date_input.text = ""
        self.editing_index = None
        self.save_button.text = "Add Task"

    def refresh_tasks(self):

        self.task_list.clear_widgets()

        total = len(self.tasks)
        completed = sum(
            1 for task in self.tasks
            if task.get("completed", False)
        )
        pending = total - completed

        self.count_label.text = (
            f"{total} tasks  |  {pending} pending  |  {completed} completed"
        )

        filtered_tasks = []

        for index, task in enumerate(self.tasks):

            is_completed = task.get("completed", False)

            if self.current_filter == "Pending" and is_completed:
                continue

            if self.current_filter == "Completed" and not is_completed:
                continue

            filtered_tasks.append((index, task))

        if not filtered_tasks:

            self.task_list.add_widget(TextLabel(
                text="No tasks found.",
                color=MUTED,
                size_hint_y=None,
                height=dp(60)
            ))

            return

        for index, task in filtered_tasks:

            is_completed = task.get("completed", False)

            card = Card(
                orientation="vertical",
                padding=dp(12),
                spacing=dp(6),
                size_hint_y=None,
                height=dp(155)
            )

            title_text = task.get("title", "")

            if is_completed:
                title_text = "[s]" + title_text + "[/s]"

            card.add_widget(TextLabel(
                text=f"[b]{title_text}[/b]",
                markup=True,
                color=GREEN if is_completed else PURPLE,
                font_size=sp(14),
                size_hint_y=None,
                height=dp(25)
            ))

            description = task.get("description", "")

            if description:
                card.add_widget(TextLabel(
                    text=description,
                    color=MUTED,
                    font_size=sp(11),
                    size_hint_y=None,
                    height=dp(25)
                ))

            due_date = task.get("date", "")

            if due_date:
                card.add_widget(TextLabel(
                    text="Due: " + due_date,
                    color=MUTED,
                    font_size=sp(10),
                    size_hint_y=None,
                    height=dp(20)
                ))

            actions = BoxLayout(
                size_hint_y=None,
                height=dp(32),
                spacing=dp(6)
            )

            complete_button = Button(
                text="Undo" if is_completed else "Complete",
                background_normal="",
                background_color=LAVENDER,
                color=PURPLE,
                font_size=sp(10)
            )

            complete_button.bind(
                on_release=lambda instance, i=index:
                    self.toggle_task(i)
            )

            edit_button = Button(
                text="Edit",
                background_normal="",
                background_color=WHITE,
                color=PURPLE,
                font_size=sp(10)
            )

            edit_button.bind(
                on_release=lambda instance, i=index:
                    self.edit_task(i)
            )

            delete_button = Button(
                text="Delete",
                background_normal="",
                background_color=(0.96, 0.89, 0.89, 1),
                color=RED,
                font_size=sp(10)
            )

            delete_button.bind(
                on_release=lambda instance, i=index:
                    self.delete_task(i)
            )

            actions.add_widget(complete_button)
            actions.add_widget(edit_button)
            actions.add_widget(delete_button)

            card.add_widget(actions)
            self.task_list.add_widget(card)


# ==========================================
# PROFILE SCREEN
# ==========================================

class ProfileScreen(Screen):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        scroll, content = make_scroll_content()

        content.add_widget(TextLabel(
            text="[b]My Space[/b]",
            markup=True,
            font_size=sp(26),
            size_hint_y=None,
            height=dp(45)
        ))

        content.add_widget(TextLabel(
            text="A space that feels like yours.",
            color=MUTED,
            font_size=sp(12),
            size_hint_y=None,
            height=dp(25)
        ))

        profile_card = Card(
            bg=LAVENDER,
            orientation="vertical",
            padding=dp(22),
            spacing=dp(10),
            size_hint_y=None,
            height=dp(170)
        )

        profile_card.add_widget(TextLabel(
            text="[b]AURA[/b]",
            markup=True,
            color=PURPLE,
            font_size=sp(28),
            halign="center"
        ))

        profile_card.add_widget(TextLabel(
            text="Your personal AI companion",
            color=DARK,
            font_size=sp(13),
            halign="center"
        ))

        content.add_widget(profile_card)

        content.add_widget(TextLabel(
            text="[b]Your space[/b]",
            markup=True,
            font_size=sp(19),
            size_hint_y=None,
            height=dp(35)
        ))

        options = [
            ("About AURA", "Your everyday AI companion"),
            ("Privacy", "Your notes and tasks are stored locally"),
            ("App version", "AURA 1.0")
        ]

        for title, subtitle in options:

            card = Card(
                orientation="vertical",
                padding=dp(15),
                spacing=dp(5),
                size_hint_y=None,
                height=dp(85)
            )

            card.add_widget(TextLabel(
                text=f"[b]{title}[/b]",
                markup=True,
                color=PURPLE,
                font_size=sp(14),
                size_hint_y=None,
                height=dp(25)
            ))

            card.add_widget(TextLabel(
                text=subtitle,
                color=MUTED,
                font_size=sp(11),
                size_hint_y=None,
                height=dp(22)
            ))

            content.add_widget(card)

        self.add_widget(scroll)


# ==========================================
# BOTTOM NAVIGATION
# ==========================================

class NavigationBar(BoxLayout):

    def __init__(self, screen_manager, **kwargs):
        super().__init__(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(65),
            padding=[dp(5), dp(5)],
            spacing=dp(3),
            **kwargs
        )

        self.screen_manager = screen_manager
        self.buttons = {}

        navigation_items = [
            ("Home", "home"),
            ("Chat", "chat"),
            ("Notes", "notes"),
            ("Tasks", "tasks"),
            ("Profile", "profile")
        ]

        for label, screen_name in navigation_items:

            button = Button(
                text=label,
                background_normal="",
                background_down="",
                background_color=LAVENDER,
                color=PURPLE,
                font_size=sp(11),
                bold=True
            )

            button.bind(
                on_release=lambda instance, name=screen_name:
                    self.change_screen(name)
            )

            self.buttons[screen_name] = button
            self.add_widget(button)

        self.update_active_button("home")

    def change_screen(self, screen_name):

        self.screen_manager.current = screen_name
        self.update_active_button(screen_name)

    def update_active_button(self, active_screen):

        for screen_name, button in self.buttons.items():

            if screen_name == active_screen:
                button.background_color = PURPLE
                button.color = WHITE
            else:
                button.background_color = LAVENDER
                button.color = PURPLE


# ==========================================
# MAIN APPLICATION
# ==========================================

class AuraApp(App):

    def build(self):

        self.title = "AURA"

        Window.clearcolor = BG

        root = BoxLayout(
            orientation="vertical",
            spacing=0
        )

        self.screen_manager = ScreenManager()

        self.screen_manager.add_widget(
            HomeScreen(name="home")
        )

        self.screen_manager.add_widget(
            ChatScreen(name="chat")
        )

        self.screen_manager.add_widget(
            NotesScreen(name="notes")
        )

        self.screen_manager.add_widget(
            TasksScreen(name="tasks")
        )

        self.screen_manager.add_widget(
            ProfileScreen(name="profile")
        )

        root.add_widget(self.screen_manager)

        self.navigation = NavigationBar(
            self.screen_manager
        )

        root.add_widget(self.navigation)

        self.screen_manager.bind(
            current=self.on_screen_change
        )

        return root

    def on_screen_change(self, instance, screen_name):

        self.navigation.update_active_button(screen_name)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    AuraApp().run()