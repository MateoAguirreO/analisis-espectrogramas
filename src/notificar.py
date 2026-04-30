#!/usr/bin/env python
"""
Envía un email de notificación al finalizar el entrenamiento.

Uso:
    python src/notificar.py --asunto "Entrenamiento completo" --cuerpo "Todos los folds OK"

Requiere variables de entorno:
    NOTIFY_FROM     correo remitente (Gmail)
    NOTIFY_PASSWORD contraseña de aplicación Gmail
    NOTIFY_TO       correo destinatario
"""

import argparse
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


def enviar(asunto, cuerpo):
    from_addr = os.environ.get("NOTIFY_FROM")
    password  = os.environ.get("NOTIFY_PASSWORD")
    to_addr   = os.environ.get("NOTIFY_TO", from_addr)

    if not from_addr or not password:
        print("NOTIFY_FROM y NOTIFY_PASSWORD no configurados — email omitido.")
        return

    msg = MIMEMultipart()
    msg["From"]    = from_addr
    msg["To"]      = to_addr
    msg["Subject"] = asunto
    msg.attach(MIMEText(cuerpo, "plain"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(from_addr, password)
        s.sendmail(from_addr, to_addr, msg.as_string())

    print(f"Email enviado a {to_addr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asunto", default="Entrenamiento finalizado")
    parser.add_argument("--cuerpo", default="El pipeline ha terminado.")
    args = parser.parse_args()
    enviar(args.asunto, args.cuerpo)


if __name__ == "__main__":
    main()
