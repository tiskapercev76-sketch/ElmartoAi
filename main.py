import os
import telebot
from dotenv import load_dotenv
from recommender import recommend

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
bot = telebot.TeleBot(BOT_TOKEN, threaded=False)

@bot.message_handler(commands=['start'])
def start(message):
    bot.send_message(message.chat.id,
                     "Привет! Напиши описание человека, и я подберу магнит 😉")

@bot.message_handler(func=lambda _: True)
def handle(message):
    desc = message.text.strip()
    bot.send_message(message.chat.id, "Ищу лучший подарок... 🔍")

    try:
        result = recommend(desc)
        caption = (
            f"🎁 *{result['name']}*\n\n"
            f"{result['comment']}\n\n"
            f"🔗 [Ссылка]({result['link']})"
        )
        bot.send_photo(
            message.chat.id,
            result["photo"],
            caption=caption,
            parse_mode="Markdown"
        )
    except Exception as e:
        bot.send_message(message.chat.id, f"Ошибка: {e}")

if __name__ == "__main__":
    bot.polling(non_stop=True, interval=0, timeout=50)
