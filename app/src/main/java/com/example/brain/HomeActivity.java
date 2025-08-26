package com.example.brain;

import android.content.Intent;
import android.os.Bundle;
import android.widget.Button;

import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.appbar.MaterialToolbar;

public class HomeActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_home);

        // Setup Toolbar
        MaterialToolbar toolbar = findViewById(R.id.topAppBar);
        setSupportActionBar(toolbar);
        if (getSupportActionBar() != null) {
            getSupportActionBar().setTitle("Brain Tumor Detection");
        }

        // Buttons
       // Button btnLearn = findViewById(R.id.btnLearnMore);
        Button btnPredict = findViewById(R.id.btnPredict);

        // Learn More button → open InfoActivity
     //   btnLearn.setOnClickListener(v -> {
         //   Intent intent = new Intent(HomeActivity.this, InfoActivity.class);
       //     startActivity(intent);
      //  });

        // Predict button → open MainActivity
        btnPredict.setOnClickListener(v -> {
            Intent intent = new Intent(HomeActivity.this, MainActivity.class);
            startActivity(intent);
        });
    }
}
