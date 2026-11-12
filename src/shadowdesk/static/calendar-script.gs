// ShadowDesk calendar feed. Paste this into a new project at script.google.com,
// then Deploy > New deployment > Web app (Execute as: Me, Who has access: Anyone).
// It sends today's and the next two days' events from every calendar you show in
// Google Calendar, each with its own colour. Read-only.

// Google Calendar's event colours, by colour number (Lavender, Sage, Grape, ...).
var EVENT_COLORS = {"1": "#7986cb", "2": "#33b679", "3": "#8e24aa", "4": "#e67c73", "5": "#f6bf26",
  "6": "#f4511e", "7": "#039be5", "8": "#616161", "9": "#3f51b5", "10": "#0b8043", "11": "#d50000"};

function doGet() {
  var tz = Session.getScriptTimeZone();
  var start = new Date();
  start.setHours(0, 0, 0, 0);
  var end = new Date(start.getTime() + 3 * 24 * 3600 * 1000);
  var events = [];
  CalendarApp.getAllCalendars().forEach(function (cal) {
    if (!cal.isSelected() || cal.isHidden()) return;
    cal.getEvents(start, end).forEach(function (ev) {
      if (ev.getMyStatus() === CalendarApp.GuestStatus.NO) return;  // declined
      var allDay = ev.isAllDayEvent();
      events.push({
        title: ev.getTitle(),
        location: ev.getLocation(),
        all_day: allDay,
        start: allDay ? Utilities.formatDate(ev.getAllDayStartDate(), tz, "yyyy-MM-dd") : ev.getStartTime().toISOString(),
        end: allDay ? Utilities.formatDate(ev.getAllDayEndDate(), tz, "yyyy-MM-dd") : ev.getEndTime().toISOString(),
        color: EVENT_COLORS[ev.getColor()] || cal.getColor()
      });
    });
  });
  return ContentService.createTextOutput(JSON.stringify({shadowdesk: 1, events: events}))
    .setMimeType(ContentService.MimeType.JSON);
}
