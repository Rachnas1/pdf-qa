"""Create library_handbook.pdf, a handbook for a made-up library.

Run with: python sample/make_sample.py
"""
from pathlib import Path

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

PAGES = [
    ("Joining", "Anyone who lives or works in the town can join for free. Bring one document that shows your address. Members under sixteen need a parent to sign the form."),
    ("Borrowing", "Members may borrow up to twelve books at a time. Each loan lasts three weeks. A loan can be renewed twice unless another member has reserved the book."),
    ("Late returns", "A late book costs twenty cents per day. The charge stops at five dollars for each book. Children under twelve do not pay late charges."),
    ("Study rooms", "Study rooms hold six people and can be booked for two hours. Bookings open seven days ahead. A room is released after fifteen minutes if nobody arrives."),
    ("Computers and printing", "Computers are free to use for one hour. Black and white printing costs ten cents per page. Color printing costs forty cents per page."),
    ("Lost items", "Report a lost membership card at the front desk. A replacement card costs two dollars. Lost books are charged at their purchase price."),
    ("Events", "Story time for young children runs every Saturday morning. The writing group meets on the first Tuesday of each month. Events are free, but places are limited."),
    ("Food and noise", "Covered drinks are allowed on every floor. Meals may only be eaten in the ground floor cafe. The top floor is a silent area, so phone calls are not allowed there."),
]

styles = getSampleStyleSheet()
story = []
for title, text in PAGES:
    story += [Paragraph(title, styles["Heading1"]), Paragraph(text, styles["BodyText"]), PageBreak()]
target = Path(__file__).with_name("library_handbook.pdf")
SimpleDocTemplate(str(target), title="Sample library handbook", invariant=1).build(story[:-1])
