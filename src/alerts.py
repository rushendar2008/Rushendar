import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from plyer import notification
import threading
import time

class AlertManager:
    def __init__(self, config, logger):
        self.config = config['alerts']
        self.logger = logger
        self.last_alert_time = 0
        self.cooldown = self.config.get('alert_cooldown', 10)
        
    def send_alert(self, message, title="Vision System Alert"):
        """Sends an alert respecting the cooldown period."""
        current_time = time.time()
        if current_time - self.last_alert_time < self.cooldown:
            return # Skip if within cooldown
            
        self.last_alert_time = current_time
        
        if self.config.get('desktop_notifications', False):
            self._send_desktop_notification(title, message)
            
        if self.config.get('email_notifications', False):
            threading.Thread(target=self._send_email, args=(title, message), daemon=True).start()

    def _send_desktop_notification(self, title, message):
        try:
            notification.notify(
                title=title,
                message=message,
                app_name="AI Vision System",
                timeout=5
            )
            self.logger.info(f"Desktop notification sent: {title} - {message}")
        except Exception as e:
            self.logger.error(f"Failed to send desktop notification: {e}")

    def _send_email(self, title, message):
        email_settings = self.config.get('email_settings', {})
        if not email_settings:
            self.logger.warning("Email settings not configured.")
            return

        try:
            msg = MIMEMultipart()
            msg['From'] = email_settings.get('sender_email')
            msg['To'] = email_settings.get('receiver_email')
            msg['Subject'] = title

            msg.attach(MIMEText(message, 'plain'))

            server = smtplib.SMTP(email_settings.get('smtp_server'), email_settings.get('smtp_port'))
            server.starttls()
            server.login(email_settings.get('sender_email'), email_settings.get('sender_password'))
            text = msg.as_string()
            server.sendmail(email_settings.get('sender_email'), email_settings.get('receiver_email'), text)
            server.quit()
            
            self.logger.info(f"Email alert sent successfully: {title}")
        except Exception as e:
            self.logger.error(f"Failed to send email alert: {e}")
