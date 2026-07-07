// Create map
var map = L.map('map').setView([35.6595, 139.7005], 17);

L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap'
}).addTo(map);

// Marker
L.marker([35.6595, 139.7005])
    .addTo(map)
    .bindPopup("Live Crowd Monitoring")
    .openPopup();
setInterval(function () {

    document.getElementById("liveVideo").src =
        "/live_frame?" + new Date().getTime();

}, 100);
setInterval(function(){

fetch("/live_data")

.then(response=>response.json())

.then(data=>{

document.getElementById("people").innerHTML=data.people_count;

document.getElementById("density").innerHTML=data.density;

document.getElementById("adcri").innerHTML=data.adcri;

document.getElementById("future").innerHTML=data.future_risk;

document.getElementById("recommendation").innerHTML=data.recommendation;

});

},500);
