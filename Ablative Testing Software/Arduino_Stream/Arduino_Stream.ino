#include <Wire.h>
#include <Streaming.h>
#include <Adafruit_I2CDevice.h>
#include <Adafruit_I2CRegister.h>
#include "Adafruit_MCP9600.h"

#define I2C_ADDRESS_abl (0x67)
#define I2C_ADDRESS_gra (0x66)

Adafruit_MCP9600 abl;
Adafruit_MCP9600 gra;

/* Set and print ambient resolution */
Ambient_Resolution ambientRes = RES_ZERO_POINT_0625;

void setup()
{
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }
  Serial.println("MCP9600 HW test");

   /* Initialise the driver with I2C_ADDRESS and the default I2C bus. */
  if (! abl.begin(I2C_ADDRESS_abl)) {
    Serial.println("Ablative sensor not found. Check wiring!");
    while (1);
  }

  if (! gra.begin(I2C_ADDRESS_gra)) {
    Serial.println("Graphite sensor not found. Check wiring!");
    while (1);
  }

  Serial.println("Found Sensors!");

  /* Set and print ambient resolution */
  abl.setAmbientResolution(ambientRes);
  Serial.print("Ablative Ambient Resolution set to: ");
  switch (ambientRes) {
    case RES_ZERO_POINT_25:    Serial.println("0.25°C"); break;
    case RES_ZERO_POINT_125:   Serial.println("0.125°C"); break;
    case RES_ZERO_POINT_0625:  Serial.println("0.0625°C"); break;
    case RES_ZERO_POINT_03125: Serial.println("0.03125°C"); break;
  }
  
  gra.setAmbientResolution(ambientRes);
  Serial.print("Graphite Ambient Resolution set to: ");
  switch (ambientRes) {
    case RES_ZERO_POINT_25:    Serial.println("0.25°C"); break;
    case RES_ZERO_POINT_125:   Serial.println("0.125°C"); break;
    case RES_ZERO_POINT_0625:  Serial.println("0.0625°C"); break;
    case RES_ZERO_POINT_03125: Serial.println("0.03125°C"); break;
  }

  abl.setADCresolution(MCP9600_ADCRESOLUTION_18);
  Serial.print("Ablative ADC resolution set to ");
  switch (abl.getADCresolution()) {
    case MCP9600_ADCRESOLUTION_18:   Serial.print("18"); break;
    case MCP9600_ADCRESOLUTION_16:   Serial.print("16"); break;
    case MCP9600_ADCRESOLUTION_14:   Serial.print("14"); break;
    case MCP9600_ADCRESOLUTION_12:   Serial.print("12"); break;
  }
  Serial.println(" bits");
  gra.setADCresolution(MCP9600_ADCRESOLUTION_18);
  Serial.print("Graphite ADC resolution set to ");
  switch (gra.getADCresolution()) {
    case MCP9600_ADCRESOLUTION_18:   Serial.print("18"); break;
    case MCP9600_ADCRESOLUTION_16:   Serial.print("16"); break;
    case MCP9600_ADCRESOLUTION_14:   Serial.print("14"); break;
    case MCP9600_ADCRESOLUTION_12:   Serial.print("12"); break;
  }
  Serial.println(" bits");

  abl.setThermocoupleType(MCP9600_TYPE_K);
  Serial.print("Ablative Thermocouple type set to ");
  switch (abl.getThermocoupleType()) {
    case MCP9600_TYPE_K:  Serial.print("K"); break;
    case MCP9600_TYPE_J:  Serial.print("J"); break;
    case MCP9600_TYPE_T:  Serial.print("T"); break;
    case MCP9600_TYPE_N:  Serial.print("N"); break;
    case MCP9600_TYPE_S:  Serial.print("S"); break;
    case MCP9600_TYPE_E:  Serial.print("E"); break;
    case MCP9600_TYPE_B:  Serial.print("B"); break;
    case MCP9600_TYPE_R:  Serial.print("R"); break;
  }
  Serial.println(" type");
  gra.setThermocoupleType(MCP9600_TYPE_K);
  Serial.print("Graphite Thermocouple type set to ");
  switch (gra.getThermocoupleType()) {
    case MCP9600_TYPE_K:  Serial.print("K"); break;
    case MCP9600_TYPE_J:  Serial.print("J"); break;
    case MCP9600_TYPE_T:  Serial.print("T"); break;
    case MCP9600_TYPE_N:  Serial.print("N"); break;
    case MCP9600_TYPE_S:  Serial.print("S"); break;
    case MCP9600_TYPE_E:  Serial.print("E"); break;
    case MCP9600_TYPE_B:  Serial.print("B"); break;
    case MCP9600_TYPE_R:  Serial.print("R"); break;
  }
  Serial.println(" type");

  abl.setFilterCoefficient(3);
  Serial.print("Ablative Filter coefficient value set to: ");
  Serial.println(abl.getFilterCoefficient());
  gra.setFilterCoefficient(3);
  Serial.print("Graphite Filter coefficient value set to: ");
  Serial.println(gra.getFilterCoefficient());

  abl.setAlertTemperature(1, 30);
  Serial.print("Ablative Alert #1 temperature set to ");
  Serial.println(abl.getAlertTemperature(1));
  abl.configureAlert(1, true, true);  // alert 1 enabled, rising temp
  
  gra.setAlertTemperature(1, 30);
  Serial.print("Graphite Alert #1 temperature set to ");
  Serial.println(gra.getAlertTemperature(1));
  gra.configureAlert(1, true, true);  // alert 1 enabled, rising temp

  abl.enable(true);
  gra.enable(true);

  Serial.println(F("------------------------------"));

}

void loop()
{
  unsigned long elapsed = millis();  // milliseconds since start
  
  Serial.print(abl.readThermocouple()); // ablative temp
  Serial.print(",");
  Serial.print(abl.readAmbient()); // ablative ambient
  Serial.print(",");
  Serial.print(gra.readThermocouple()); // graphite temp
  Serial.print(",");
  Serial.print(gra.readAmbient()); // graphite ambient
  Serial.print(",");
  Serial.println(millis()); // time since start

  delay(500);
}
